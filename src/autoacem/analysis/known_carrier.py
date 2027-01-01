"""Immutable data contracts for known-carrier localization evidence.

These types intentionally contain no scoring or action policy. They preserve
the geometry and raw survey facts needed to rerun a later likelihood or
registration model without rewriting historical execution evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..adapters.twin_samples import GridProfile, grid_profile, grid_profile_digest
from ..instrument.types import StagePosition
from ..observation.records import FrameRef
from ..survey_contract import SurveyContract, contract_digest
from .carrier import FrameClass
from .carrier_geometry import CarrierFrame

_UNIT_TOLERANCE = 1e-6
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MINIMUM_PROFILE_MATCHES = 3
_REGISTRATION_GATE_SCHEMA = "autoacem.known-profile-registration-gate"
_REGISTRATION_GATE_VERSION = 1
_REGISTRATION_MODEL_SCHEMA = "autoacem.known-profile-registration-model"
_REGISTRATION_MODEL_VERSION = 1
_PROFILE_ASSIGNMENT_RULE = "strict-increasing-profile-indices-v1"
_FRAME_ORIENTATION_RULE = "carrier-frame-right-handed-outward-v1"
_RESIDUAL_MODEL = "carrier-tangent-and-outward-centres-v1"
_AMBIGUITY_MODEL = "runner-up-rms-margin-with-full-profile-lower-bound-v1"
_WIDTH_FEATURE_MODEL = "raw-support-ridge-width-not-gated-v1"
_UNCERTAINTY_MODEL = "max-anchor-or-residual-over-sqrt-match-count-v1"


def _require_xy(point: StagePosition, *, name: str) -> tuple[float, float]:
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


def _require_unit(x: float, y: float, *, name: str) -> None:
    x = _require_finite(x, name=f"{name}_x")
    y = _require_finite(y, name=f"{name}_y")
    if not math.isclose(math.hypot(x, y), 1.0, rel_tol=0.0, abs_tol=_UNIT_TOLERANCE):
        raise ValueError(f"{name} must be a unit vector")


def _require_digest(value: str, *, name: str) -> str:
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


class FlankLine(BaseModel):
    """One post flank represented as a stage point and a unit line direction."""

    model_config = ConfigDict(frozen=True)

    point: StagePosition
    direction_x: float
    direction_y: float

    @model_validator(mode="after")
    def _valid_line(self) -> FlankLine:
        _require_xy(self.point, name="flank point")
        _require_unit(self.direction_x, self.direction_y, name="flank direction")
        return self


class ToothObservation(BaseModel):
    """A mapped tooth with fully two-dimensional centre and flank geometry."""

    model_config = ConfigDict(frozen=True)

    center: StagePosition
    left_flank: FlankLine
    right_flank: FlankLine
    width_m: float = Field(gt=0.0)
    truncated: bool
    evidence_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _valid_tooth(self) -> ToothObservation:
        _require_xy(self.center, name="tooth centre")
        _require_finite(self.width_m, name="width_m")
        if any(not evidence_id for evidence_id in self.evidence_ids):
            raise ValueError("tooth evidence_ids must not contain empty identifiers")
        return self


class SurveyEvidence(BaseModel):
    """One replayable survey-frame fact retained independently of scoring."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(min_length=1)
    position: StagePosition
    field_of_view_m: float = Field(gt=0.0)
    size_px: int = Field(ge=1)
    detector: str = Field(min_length=1)
    dwell_time_s: float = Field(gt=0.0)
    classification: FrameClass
    vacuum_fraction: float = Field(ge=0.0, le=1.0)
    bulk_fraction: float = Field(ge=0.0, le=1.0)
    thin_fraction: float = Field(ge=0.0, le=1.0)
    inward_x: float | None = None
    inward_y: float | None = None
    direction_sigma_rad: float | None = Field(default=None, ge=0.0)
    recipe: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    frame_ref: FrameRef | None = None
    sufficient_statistics_digest: str | None = None

    @model_validator(mode="after")
    def _valid_evidence(self) -> SurveyEvidence:
        _require_xy(self.position, name="survey evidence position")
        _require_finite(self.field_of_view_m, name="field_of_view_m")
        _require_finite(self.dwell_time_s, name="dwell_time_s")
        fractions = (self.vacuum_fraction, self.bulk_fraction, self.thin_fraction)
        if not all(math.isfinite(fraction) for fraction in fractions):
            raise ValueError("survey evidence fractions must be finite")
        if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("survey evidence fractions must sum to one")

        direction = (self.inward_x, self.inward_y, self.direction_sigma_rad)
        if any(value is None for value in direction) and any(value is not None for value in direction):
            raise ValueError(
                "survey evidence direction requires inward_x, inward_y, and direction_sigma_rad"
            )
        if self.inward_x is not None and self.inward_y is not None:
            _require_unit(self.inward_x, self.inward_y, name="survey evidence inward direction")
        if self.direction_sigma_rad is not None:
            _require_finite(
                self.direction_sigma_rad,
                name="direction_sigma_rad",
                nonnegative=True,
            )
        if self.frame_ref is None and self.sufficient_statistics_digest is None:
            raise ValueError(
                "survey evidence requires frame_ref or sufficient_statistics_digest for replay"
            )
        if (
            self.frame_ref is not None
            and not self.frame_ref.archival
            and self.sufficient_statistics_digest is None
        ):
            raise ValueError(
                "survey evidence requires archival frame_ref or sufficient_statistics_digest "
                "for replay"
            )
        if self.sufficient_statistics_digest is not None:
            _require_digest(
                self.sufficient_statistics_digest,
                name="sufficient_statistics_digest",
            )
        return self


def evidence_digest(evidence: Sequence[SurveyEvidence]) -> str:
    """Hash an ordered raw-evidence ledger without mutating its records."""
    if not evidence:
        raise ValueError("cannot digest an empty survey evidence ledger")
    payload = [item.model_dump(mode="json") for item in evidence]
    canonical = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _ProfileMatch:
    """One order-preserving candidate alignment, retained only during fitting."""

    profile_indices: tuple[int, ...]
    teeth: tuple[ToothObservation, ...]
    phase_m: float
    outward_band_m: float
    residual_rms_m: float
    residual_max_m: float


def _registration_gate_fingerprint(
    *,
    profile_fingerprint: str,
    residual_limit_m: float,
    minimum_ambiguity_margin_m: float,
) -> str:
    """Return the immutable identity of the non-policy registration gates."""
    payload = {
        "schema": _REGISTRATION_GATE_SCHEMA,
        "version": _REGISTRATION_GATE_VERSION,
        "profile_fingerprint": profile_fingerprint,
        "minimum_match_count": _MINIMUM_PROFILE_MATCHES,
        "residual_limit_m": residual_limit_m,
        "minimum_ambiguity_margin_m": minimum_ambiguity_margin_m,
        "residual_model": _RESIDUAL_MODEL,
        "ambiguity_model": _AMBIGUITY_MODEL,
        "width_feature_model": _WIDTH_FEATURE_MODEL,
        "profile_assignment_rule": _PROFILE_ASSIGNMENT_RULE,
        "frame_orientation_rule": _FRAME_ORIENTATION_RULE,
    }
    canonical = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _registration_model_fingerprint(
    *,
    profile_fingerprint: str,
    residual_limit_m: float,
    minimum_ambiguity_margin_m: float,
) -> str:
    """Return the versioned identity of the pure registration model and its gates."""
    payload = {
        "schema": _REGISTRATION_MODEL_SCHEMA,
        "version": _REGISTRATION_MODEL_VERSION,
        "profile_fingerprint": profile_fingerprint,
        "minimum_match_count": _MINIMUM_PROFILE_MATCHES,
        "residual_limit_m": residual_limit_m,
        "minimum_ambiguity_margin_m": minimum_ambiguity_margin_m,
        "residual_model": _RESIDUAL_MODEL,
        "ambiguity_model": _AMBIGUITY_MODEL,
        "width_feature_model": _WIDTH_FEATURE_MODEL,
        "uncertainty_model": _UNCERTAINTY_MODEL,
        "profile_assignment_rule": _PROFILE_ASSIGNMENT_RULE,
        "frame_orientation_rule": _FRAME_ORIENTATION_RULE,
    }
    canonical = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _freeze_evidence_ledger(evidence: Sequence[SurveyEvidence]) -> tuple[SurveyEvidence, ...]:
    """Materialize one typed immutable evidence ledger before registering a pose."""
    ledger = tuple(evidence)
    if any(not isinstance(record, SurveyEvidence) for record in ledger):
        raise ValueError("known-profile registration requires SurveyEvidence records")
    evidence_ids = tuple(record.evidence_id for record in ledger)
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("known-profile evidence ledger must not repeat evidence IDs")
    return ledger


def _require_ledger_evidence_ids(
    ledger: Sequence[SurveyEvidence],
    *,
    required_evidence_ids: Sequence[str],
) -> None:
    """Fail closed unless every accepted landmark occurs in the typed ledger."""
    missing_evidence_ids = set(required_evidence_ids) - {record.evidence_id for record in ledger}
    if missing_evidence_ids:
        missing = ", ".join(sorted(missing_evidence_ids))
        raise ValueError(
            "known-profile evidence ledger is missing required carrier-frame or tooth IDs: "
            f"{missing}"
        )


def _ordered_profile_matches(
    *,
    profile: GridProfile,
    carrier_frame: CarrierFrame,
    teeth: Sequence[ToothObservation],
) -> tuple[_ProfileMatch, ...]:
    """Evaluate every order-preserving landmark assignment in carrier coordinates.

    The provisional frame provides the rigid rotation and the edge-normal
    reference.  A candidate may translate only along the frame tangent; the
    common outward band is fitted from the observed tooth centres.  The R2 map
    reports support-ridge flank spacing while ``GridProfile`` records bare
    post widths, so width remains linked raw evidence but is intentionally not
    a residual component until a public shared feature definition exists.
    """
    projected = tuple((*carrier_frame.coordinates_of(tooth.center), tooth) for tooth in teeth)
    if any(tooth.truncated for _, _, tooth in projected):
        raise ValueError("known-profile registration requires non-truncated tooth evidence")
    if any(outward_m <= 0.0 for _, outward_m, _ in projected):
        raise ValueError("tooth centres must lie on the carrier-frame outward/post side")

    ordered = tuple(sorted(projected, key=lambda item: item[0]))
    if any(
        math.isclose(
            earlier[0],
            later[0],
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for earlier, later in pairwise(ordered)
    ):
        raise ValueError("known-profile registration requires distinct tooth positions")
    if len(ordered) > len(profile.posts):
        raise ValueError("more tooth observations were supplied than profile landmarks")

    matches: list[_ProfileMatch] = []
    for profile_indices in combinations(range(len(profile.posts)), len(ordered)):
        expected = tuple(profile.posts[index] for index in profile_indices)
        phase_m = math.fsum(
            along_m - post.x_center_m
            for (along_m, _outward_m, _tooth), post in zip(ordered, expected, strict=True)
        ) / len(ordered)
        outward_band_m = math.fsum(outward_m for _along_m, outward_m, _tooth in ordered) / len(
            ordered
        )
        residuals_m = tuple(
            math.sqrt(
                (along_m - (post.x_center_m + phase_m)) ** 2
                + (outward_m - outward_band_m) ** 2
            )
            for (along_m, outward_m, _tooth), post in zip(ordered, expected, strict=True)
        )
        matches.append(
            _ProfileMatch(
                profile_indices=profile_indices,
                teeth=tuple(tooth for _along_m, _outward_m, tooth in ordered),
                phase_m=phase_m,
                outward_band_m=outward_band_m,
                residual_rms_m=math.sqrt(
                    math.fsum(residual_m**2 for residual_m in residuals_m) / len(residuals_m)
                ),
                residual_max_m=max(residuals_m),
            )
        )
    return tuple(matches)


def register_known_profile(
    *,
    profile_name: str,
    carrier_frame: CarrierFrame,
    teeth: Sequence[ToothObservation],
    evidence: Sequence[SurveyEvidence],
    survey_contract: SurveyContract,
    residual_limit_m: float,
    minimum_ambiguity_margin_m: float,
) -> MountPoseObservation:
    """Register a provisional carrier frame against an order-preserving profile.

    This is deliberately a pure evidence transformation.  It creates no
    actions and no strategy score: a caller receives a publishable observation
    only after enough non-truncated teeth, a residual gate, and a profile-phase
    ambiguity gate all pass.  Evidence and contract provenance are derived
    from typed immutable inputs, never caller-provided digest strings.  The
    frame's tangent/outward axes define rotation and normal translation;
    matched tooth centres resolve the remaining along-edge translation.
    """
    profile = grid_profile(profile_name)
    profile_fingerprint = grid_profile_digest(profile)
    if not isinstance(survey_contract, SurveyContract):
        raise TypeError("known-profile registration requires a SurveyContract")
    evidence_ledger = _freeze_evidence_ledger(evidence)
    derived_evidence_digest = evidence_digest(evidence_ledger)
    derived_survey_contract_digest = contract_digest(survey_contract)
    residual_limit_m = _require_finite(
        residual_limit_m,
        name="residual_limit_m",
        nonnegative=True,
    )
    minimum_ambiguity_margin_m = _require_finite(
        minimum_ambiguity_margin_m,
        name="minimum_ambiguity_margin_m",
        nonnegative=True,
    )
    if residual_limit_m <= 0.0:
        raise ValueError("residual_limit_m must be positive")
    if minimum_ambiguity_margin_m <= 0.0:
        raise ValueError("minimum_ambiguity_margin_m must be positive")

    teeth = tuple(teeth)
    if len(teeth) < _MINIMUM_PROFILE_MATCHES:
        raise ValueError(
            "known-profile registration requires at least "
            f"{_MINIMUM_PROFILE_MATCHES} tooth observations"
        )
    matches = _ordered_profile_matches(
        profile=profile,
        carrier_frame=carrier_frame,
        teeth=teeth,
    )
    if not matches:
        raise ValueError("known-profile registration found no order-preserving match")
    ranked_matches = tuple(
        sorted(
            matches,
            key=lambda match: (
                match.residual_rms_m,
                match.residual_max_m,
                match.profile_indices,
            ),
        )
    )
    best = ranked_matches[0]
    if best.residual_rms_m > residual_limit_m or best.residual_max_m > residual_limit_m:
        raise ValueError(
            "known-profile registration residual exceeds residual_limit_m: "
            f"rms={best.residual_rms_m:.6g}, max={best.residual_max_m:.6g}, "
            f"limit={residual_limit_m:.6g}"
        )

    if len(ranked_matches) == 1:
        # A complete profile has no second in-profile phase.  The finite value
        # records a conservative lower bound that still makes the passed gate
        # explicit in the immutable observation.
        ambiguity_margin_m = max(residual_limit_m, minimum_ambiguity_margin_m)
    else:
        ambiguity_margin_m = ranked_matches[1].residual_rms_m - best.residual_rms_m
    if ambiguity_margin_m < minimum_ambiguity_margin_m:
        raise ValueError(
            "known-profile registration is ambiguous: "
            f"margin={ambiguity_margin_m:.6g}, "
            f"minimum={minimum_ambiguity_margin_m:.6g}"
        )

    origin_x, origin_y = _require_xy(carrier_frame.origin, name="carrier-frame origin")
    translation_x_m = (
        origin_x
        + best.phase_m * carrier_frame.tangent_x
        + profile.chord_offset_m * carrier_frame.outward_x
    )
    translation_y_m = (
        origin_y
        + best.phase_m * carrier_frame.tangent_y
        + profile.chord_offset_m * carrier_frame.outward_y
    )
    translation_sigma_m = max(
        carrier_frame.anchor_position_sigma_m,
        best.residual_rms_m / math.sqrt(len(best.teeth)),
    )
    theta_sigma_rad = max(
        carrier_frame.angular_sigma_rad,
        best.residual_rms_m / carrier_frame.baseline_m,
    )
    evidence_ids = (
        carrier_frame.first_anchor.evidence_id,
        carrier_frame.second_anchor.evidence_id,
        *(evidence_id for tooth in best.teeth for evidence_id in tooth.evidence_ids),
    )
    _require_ledger_evidence_ids(
        evidence_ledger,
        required_evidence_ids=evidence_ids,
    )
    return MountPoseObservation(
        profile_name=profile.name,
        profile_fingerprint=profile_fingerprint,
        translation_x_m=translation_x_m,
        translation_y_m=translation_y_m,
        theta_rad=carrier_frame.angle_rad,
        translation_sigma_x_m=translation_sigma_m,
        translation_sigma_y_m=translation_sigma_m,
        theta_sigma_rad=theta_sigma_rad,
        carrier_frame=carrier_frame,
        matched_teeth=best.teeth,
        residual_rms_m=best.residual_rms_m,
        residual_max_m=best.residual_max_m,
        residual_limit_m=residual_limit_m,
        residual_decision="accepted",
        residual_gate_fingerprint=_registration_gate_fingerprint(
            profile_fingerprint=profile_fingerprint,
            residual_limit_m=residual_limit_m,
            minimum_ambiguity_margin_m=minimum_ambiguity_margin_m,
        ),
        ambiguity_margin=ambiguity_margin_m,
        ambiguity_decision="accepted",
        publishable=True,
        evidence_ids=evidence_ids,
        evidence_digest=derived_evidence_digest,
        survey_contract_digest=derived_survey_contract_digest,
        inference_model_fingerprint=_registration_model_fingerprint(
            profile_fingerprint=profile_fingerprint,
            residual_limit_m=residual_limit_m,
            minimum_ambiguity_margin_m=minimum_ambiguity_margin_m,
        ),
    )


class MountPoseObservation(BaseModel):
    """One immutable registration result, accepted or explicitly withheld."""

    model_config = ConfigDict(frozen=True)

    profile_name: str = Field(min_length=1)
    profile_fingerprint: str
    translation_x_m: float
    translation_y_m: float
    theta_rad: float = Field(ge=-math.pi, le=math.pi)
    translation_sigma_x_m: float = Field(gt=0.0)
    translation_sigma_y_m: float = Field(gt=0.0)
    theta_sigma_rad: float = Field(gt=0.0)
    carrier_frame: CarrierFrame
    matched_teeth: tuple[ToothObservation, ...] = Field(min_length=1)
    residual_rms_m: float = Field(ge=0.0)
    residual_max_m: float = Field(ge=0.0)
    residual_limit_m: float = Field(gt=0.0)
    residual_decision: Literal["accepted", "rejected"]
    residual_gate_fingerprint: str
    ambiguity_margin: float = Field(ge=0.0)
    ambiguity_decision: Literal["accepted", "ambiguous", "rejected"]
    publishable: bool | None = None
    evidence_ids: tuple[str, ...] = Field(min_length=1)
    evidence_digest: str
    survey_contract_digest: str
    inference_model_fingerprint: str

    @model_validator(mode="before")
    @classmethod
    def _default_publication_from_decision(cls, value: object) -> object:
        if isinstance(value, dict) and "publishable" not in value:
            value = dict(value)
            value["publishable"] = (
                value.get("ambiguity_decision") == "accepted"
                and value.get("residual_decision") == "accepted"
            )
        return value

    @model_validator(mode="after")
    def _valid_pose(self) -> MountPoseObservation:
        for name in ("translation_x_m", "translation_y_m", "theta_rad"):
            _require_finite(getattr(self, name), name=name)
        for name in (
            "translation_sigma_x_m",
            "translation_sigma_y_m",
            "theta_sigma_rad",
            "residual_rms_m",
            "residual_max_m",
            "residual_limit_m",
            "ambiguity_margin",
        ):
            _require_finite(getattr(self, name), name=name, nonnegative=True)
        if self.residual_max_m < self.residual_rms_m:
            raise ValueError("residual_max_m must be at least residual_rms_m")
        for name in (
            "profile_fingerprint",
            "residual_gate_fingerprint",
            "evidence_digest",
            "survey_contract_digest",
            "inference_model_fingerprint",
        ):
            _require_digest(getattr(self, name), name=name)
        if (
            self.residual_decision == "accepted"
            and self.residual_max_m > self.residual_limit_m
        ):
            raise ValueError(
                "residual_decision cannot be accepted when residual_max_m exceeds "
                "residual_limit_m"
            )
        expected_publishable = (
            self.ambiguity_decision == "accepted" and self.residual_decision == "accepted"
        )
        if self.publishable is not expected_publishable:
            raise ValueError(
                "publishable must agree with the residual and ambiguity publication gates"
            )
        if self.ambiguity_decision == "accepted" and self.ambiguity_margin <= 0.0:
            raise ValueError("an accepted pose requires a positive ambiguity_margin")
        if self.publishable and len(self.matched_teeth) < 2:
            raise ValueError("a publishable pose requires at least two matched teeth")
        if any(not tooth.evidence_ids for tooth in self.matched_teeth) and self.publishable:
            raise ValueError("a publishable pose requires evidence IDs for every matched tooth")
        if any(not evidence_id.strip() for evidence_id in self.evidence_ids):
            raise ValueError("pose evidence_ids must not contain blank identifiers")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("pose evidence_ids must be unique")
        required_evidence_ids = {
            self.carrier_frame.first_anchor.evidence_id,
            self.carrier_frame.second_anchor.evidence_id,
            *(evidence_id for tooth in self.matched_teeth for evidence_id in tooth.evidence_ids),
        }
        missing_evidence_ids = required_evidence_ids - set(self.evidence_ids)
        if missing_evidence_ids:
            missing = ", ".join(sorted(missing_evidence_ids))
            raise ValueError(
                "pose evidence_ids must include carrier-frame anchors and matched teeth: "
                f"{missing}"
            )
        return self


__all__ = [
    "FlankLine",
    "MountPoseObservation",
    "SurveyEvidence",
    "ToothObservation",
    "evidence_digest",
    "register_known_profile",
]
