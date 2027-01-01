"""Pure finalisation and validation of replayable survey-frame evidence.

Recipes retain an acquired :class:`~autoacem.instrument.types.Frame` only while
their classifier model converges.  This module then turns the terminal
classification into immutable evidence using the frame's actual metadata and
the driver-owned archival receipt.  It deliberately contains no device I/O,
requested-coordinate state, strategy score, or registration policy.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ..data.store import SeriesWriter
from ..instrument.types import Frame
from ..observation.records import FrameRef
from .carrier import FrameClass, FrameObservation
from .known_carrier import SurveyEvidence

_SCAN_ROTATION_ZERO_TOLERANCE_RAD = 1e-12
_UNIT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class PendingSurveyFrame:
    """One frame and opaque driver receipt retained until classification is known.

    ``frame_ref`` keeps the historical handoff field name, but its runtime
    value is the opaque signed receipt created by the completed archival
    append; finalisation alone asks the independent writer verifier for the
    public :class:`~autoacem.observation.records.FrameRef` from it.
    """

    frame: Frame
    frame_ref: object | None
    purpose: str


def verify_pending_survey_frames(
    pending: Sequence[PendingSurveyFrame],
) -> tuple[FrameRef, ...]:
    """Verify exact archival identities without assigning image classifications.

    A bounded survey can finish before empirical levels resolve.  Its frames
    still belong in the public archival accounting, but turning them into
    :class:`SurveyEvidence` would require inventing terminal observations.
    This narrower publication path proves only what the driver receipt proves:
    the exact frame was appended to an archival series, in caller order.
    """
    frame_refs: list[FrameRef] = []
    identities: set[tuple[str, int]] = set()
    for item in tuple(pending):
        if not isinstance(item, PendingSurveyFrame):
            raise TypeError("pending survey-frame verification requires PendingSurveyFrame records")
        _data, frame_ref = _validate_pending_frame(item)
        identity = (frame_ref.key, frame_ref.index)
        if identity in identities:
            raise ValueError(
                "pending survey frames contain duplicate archival frame identity: "
                f"{frame_ref.key}:{frame_ref.index}"
            )
        identities.add(identity)
        frame_refs.append(frame_ref)
    return tuple(frame_refs)


def finalise_survey_evidence(
    pending: Sequence[PendingSurveyFrame],
    observations: Sequence[FrameObservation],
    *,
    recipe: str,
    direction_sigma_rad: Sequence[float | None] | float | None,
) -> tuple[SurveyEvidence, ...]:
    """Build one immutable record per acquired frame in acquisition order.

    The caller supplies final observations, not transient classifications.  A
    record is replayable only with the real archival reference returned by the
    plan driver; no requested target or recipe setting is used as evidence.
    """
    pending_items = tuple(pending)
    observation_items = tuple(observations)
    if len(pending_items) != len(observation_items):
        raise ValueError(
            "survey evidence finalisation requires equal pending and observation counts"
        )
    sigma_values = _direction_sigmas(direction_sigma_rad, count=len(pending_items))

    records = tuple(
        _final_record(item, observation, recipe=recipe, direction_sigma_rad=sigma)
        for item, observation, sigma in zip(
            pending_items, observation_items, sigma_values, strict=True
        )
    )
    return validate_survey_ledger(records)


def validate_survey_ledger(
    records: Sequence[SurveyEvidence],
    *,
    required_evidence_ids: Collection[str] = (),
    require_archival_frames: bool = True,
) -> tuple[SurveyEvidence, ...]:
    """Return the same immutable records after strict ordered-ledger checks."""
    ledger = tuple(records)
    evidence_ids: set[str] = set()
    frame_identities: set[tuple[str, int]] = set()

    for record in ledger:
        if not isinstance(record, SurveyEvidence):
            raise TypeError("survey evidence ledger requires SurveyEvidence records")
        try:
            SurveyEvidence.model_validate(record.model_dump(mode="python"))
        except ValueError as exc:
            raise ValueError("survey evidence ledger contains an invalid record") from exc

        if not record.evidence_id:
            raise ValueError("survey evidence ledger contains an empty evidence ID")
        if record.evidence_id in evidence_ids:
            raise ValueError(
                f"survey evidence ledger contains duplicate evidence ID: {record.evidence_id}"
            )
        evidence_ids.add(record.evidence_id)

        frame_ref = record.frame_ref
        if require_archival_frames and (frame_ref is None or not frame_ref.archival):
            raise ValueError("survey evidence ledger requires archival frame references")
        if frame_ref is None:
            continue
        _validate_frame_ref(frame_ref)
        identity = (frame_ref.key, frame_ref.index)
        if identity in frame_identities:
            raise ValueError(
                "survey evidence ledger contains duplicate archival frame identity: "
                f"{frame_ref.key}:{frame_ref.index}"
            )
        frame_identities.add(identity)

    required_ids = set(required_evidence_ids)
    missing_ids = required_ids - evidence_ids
    if missing_ids:
        missing = ", ".join(sorted(missing_ids))
        raise ValueError(f"survey evidence ledger is missing required evidence IDs: {missing}")
    return ledger


def _final_record(
    pending: PendingSurveyFrame,
    observation: FrameObservation,
    *,
    recipe: str,
    direction_sigma_rad: float | None,
) -> SurveyEvidence:
    if not isinstance(pending, PendingSurveyFrame):
        raise TypeError("survey evidence finalisation requires PendingSurveyFrame records")
    if not isinstance(observation, FrameObservation):
        raise TypeError("survey evidence finalisation requires FrameObservation records")

    data, frame_ref = _validate_pending_frame(pending)
    frame = pending.frame
    inward_x, inward_y, sigma = _stage_direction(
        frame=frame,
        observation=observation,
        direction_sigma_rad=direction_sigma_rad,
    )
    return SurveyEvidence(
        evidence_id=f"survey:{frame_ref.key}:{frame_ref.index}",
        position=frame.metadata.stage,
        field_of_view_m=frame.metadata.field_of_view_m,
        size_px=data.shape[0],
        detector=frame.metadata.detector,
        dwell_time_s=frame.metadata.dwell_time_s,
        classification=observation.klass,
        vacuum_fraction=observation.vacuum_fraction,
        bulk_fraction=observation.bulk_fraction,
        thin_fraction=observation.thin_fraction,
        inward_x=inward_x,
        inward_y=inward_y,
        direction_sigma_rad=sigma,
        recipe=recipe,
        purpose=pending.purpose,
        frame_ref=frame_ref,
    )


def _direction_sigmas(
    direction_sigma_rad: Sequence[float | None] | float | None,
    *,
    count: int,
) -> tuple[float | None, ...]:
    if isinstance(direction_sigma_rad, Sequence) and not isinstance(
        direction_sigma_rad, str | bytes
    ):
        values = tuple(direction_sigma_rad)
        if len(values) != count:
            raise ValueError("direction_sigma_rad sequence must match pending survey-frame count")
        return values
    return (direction_sigma_rad,) * count


def _validate_pending_frame(pending: PendingSurveyFrame) -> tuple[np.ndarray, FrameRef]:
    """Reject a fabricated or inconsistent archival receipt before finalising."""
    receipt = pending.frame_ref
    frame_ref = SeriesWriter._verify_archival_append_receipt(receipt, pending.frame)
    if frame_ref is None:
        raise ValueError("driver-minted archival receipt does not match the acquired frame")
    if not frame_ref.archival:
        raise ValueError("survey evidence finalisation requires an archival frame reference")
    _validate_frame_ref(frame_ref)

    data = np.asarray(pending.frame.data)
    if data.ndim != 2:
        raise ValueError("survey evidence finalisation requires a two-dimensional frame")
    if data.shape[0] < 1 or data.shape[1] < 1 or data.shape[0] != data.shape[1]:
        raise ValueError("survey evidence finalisation requires a non-empty square frame")
    if not np.issubdtype(data.dtype, np.number):
        raise ValueError("survey evidence finalisation requires a numeric frame dtype")
    if frame_ref.shape != tuple(data.shape):
        raise ValueError("archival frame reference shape does not match acquired frame data")
    if frame_ref.dtype != str(data.dtype):
        raise ValueError("archival frame reference dtype does not match acquired frame data")
    return data, frame_ref


def _validate_frame_ref(frame_ref: FrameRef) -> None:
    if not frame_ref.key:
        raise ValueError("survey evidence frame reference requires a non-empty key")
    if frame_ref.index < 0:
        raise ValueError("survey evidence frame reference requires a non-negative index")
    if not frame_ref.shape:
        raise ValueError("survey evidence frame reference requires a non-empty shape")
    if not frame_ref.dtype:
        raise ValueError("survey evidence frame reference requires a dtype")


def _stage_direction(
    *,
    frame: Frame,
    observation: FrameObservation,
    direction_sigma_rad: float | None,
) -> tuple[float | None, float | None, float | None]:
    """Return a stage direction only for a verified zero-rotation scan basis."""
    if observation.klass is not FrameClass.EDGE:
        return None, None, None
    direction = _unit_direction(observation.metal_direction)
    sigma = _finite_nonnegative(direction_sigma_rad)
    scan_rotation_rad = frame.metadata.scan_rotation_rad
    if direction is None or sigma is None or not _is_verified_zero_scan_rotation(scan_rotation_rad):
        return None, None, None
    return direction[0], direction[1], sigma


def _unit_direction(direction: tuple[float, float] | None) -> tuple[float, float] | None:
    if direction is None or len(direction) != 2:
        return None
    x, y = direction
    if not _is_finite_real(x) or not _is_finite_real(y):
        return None
    x_float = float(x)
    y_float = float(y)
    if not math.isclose(
        math.hypot(x_float, y_float),
        1.0,
        rel_tol=0.0,
        abs_tol=_UNIT_TOLERANCE,
    ):
        return None
    return x_float, y_float


def _finite_nonnegative(value: float | None) -> float | None:
    if not _is_finite_real(value) or float(value) < 0.0:
        return None
    return float(value)


def _is_verified_zero_scan_rotation(value: float | None) -> bool:
    return _is_finite_real(value) and math.isclose(
        float(value),
        0.0,
        rel_tol=0.0,
        abs_tol=_SCAN_ROTATION_ZERO_TOLERANCE_RAD,
    )


def _is_finite_real(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


__all__ = ["PendingSurveyFrame", "finalise_survey_evidence", "validate_survey_ledger"]
