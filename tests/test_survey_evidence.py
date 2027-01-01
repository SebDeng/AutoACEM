"""Pure finalisation of archival survey-frame evidence."""

from __future__ import annotations

import importlib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis import (
    FrameClass,
    FrameObservation,
    PendingSurveyFrame,
    finalise_survey_evidence,
    validate_survey_ledger,
    verify_pending_survey_frames,
)
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition
from autoacem.observation import ObservationLog
from autoacem.observation.records import FrameRef
from autoacem.plans import PlanDriver, StashFrame
from autoacem.recipes.engine import RecipeContext

_UM = 1e-6


def _frame(*, scan_rotation_rad: float | None = 0.0, shape: tuple[int, ...] = (32, 32)) -> Frame:
    """Build an acquired frame whose metadata differs from any caller target."""
    return Frame(
        data=np.full(shape, 17, dtype=np.uint16),
        metadata=FrameMetadata(
            acquired_at=datetime(2026, 8, 23, tzinfo=UTC),
            detector="DF-S",
            optical_mode=OpticalMode.STEM,
            field_of_view_m=23.1 * _UM,
            pixel_size_m=23.1 * _UM / 32,
            defocus_m=0.0,
            dwell_time_s=3.0e-6,
            stage=StagePosition(x=123.0 * _UM, y=-456.0 * _UM),
            is_beam_blanked=False,
            scan_rotation_rad=scan_rotation_rad,
        ),
    )


def _edge_observation(*, direction: tuple[float, float] | None = (0.0, -1.0)) -> FrameObservation:
    return FrameObservation(
        klass=FrameClass.EDGE,
        vacuum_fraction=0.25,
        bulk_fraction=0.65,
        thin_fraction=0.10,
        mean=17.0,
        metal_direction=direction,
    )


def _stash_with_receipt(frame: Frame):
    receipt = yield StashFrame(prefix="survey", frame=frame, return_frame_ref=True)
    return receipt


@pytest.fixture
def make_pending(tmp_path: Path):
    """Build pending frames only from receipts a real driver minted."""
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=80))
    events = EventBus()
    context = RecipeContext(
        microscope=twin,
        datastore=DataStore(tmp_path, events=events),
        events=events,
        data_keys=[],
        observation_log=ObservationLog(tmp_path),
        recipe_name="test",
        instrument_info=twin.describe(),
    )

    try:

        def build(
            *,
            scan_rotation_rad: float | None = 0.0,
            shape: tuple[int, ...] = (32, 32),
        ) -> PendingSurveyFrame:
            frame = _frame(scan_rotation_rad=scan_rotation_rad, shape=shape)
            receipt = PlanDriver(context).drive(_stash_with_receipt(frame))
            return PendingSurveyFrame(
                frame=frame,
                frame_ref=receipt,
                purpose="edge_search_walk",
            )

        yield build
    finally:
        twin.close()


def test_finalise_uses_actual_acquired_frame_metadata(make_pending) -> None:
    """A requested move cannot replace the state the instrument recorded."""
    pending = make_pending()

    record = finalise_survey_evidence(
        (pending,),
        (_edge_observation(),),
        recipe="find_carrier_edge",
        direction_sigma_rad=0.2,
    )[0]

    assert record.evidence_id == f"survey:{pending.frame_ref.key}:{pending.frame_ref.index}"
    assert record.position == StagePosition(x=123.0 * _UM, y=-456.0 * _UM)
    assert record.field_of_view_m == pytest.approx(23.1 * _UM)
    assert record.size_px == 32
    assert record.detector == "DF-S"
    assert record.dwell_time_s == pytest.approx(3.0e-6)
    assert record.frame_ref == pending.frame_ref.frame_ref
    assert (record.inward_x, record.inward_y, record.direction_sigma_rad) == (0.0, -1.0, 0.2)


def test_verify_pending_frames_publishes_ordered_refs_without_inventing_classes(
    make_pending,
) -> None:
    """Unresolved levels may verify storage identity without fabricating an observation."""
    first = make_pending()
    second = make_pending()

    frame_refs = verify_pending_survey_frames((second, first))

    assert frame_refs == (second.frame_ref.frame_ref, first.frame_ref.frame_ref)


def test_verify_pending_frames_rejects_duplicate_or_mismatched_receipts(make_pending) -> None:
    """An unclassified publication keeps the same exact-frame and unique-identity boundary."""
    pending = make_pending()
    replacement = PendingSurveyFrame(
        frame=_frame(),
        frame_ref=pending.frame_ref,
        purpose=pending.purpose,
    )

    with pytest.raises(ValueError, match="duplicate archival"):
        verify_pending_survey_frames((pending, pending))
    with pytest.raises(ValueError, match="does not match"):
        verify_pending_survey_frames((replacement,))


def test_finalise_rejects_hand_built_frame_ref_but_accepts_driver_receipt(make_pending) -> None:
    """Matching public fields cannot substitute for a successful driver append."""
    frame = _frame()
    forged = PendingSurveyFrame(
        frame=frame,
        frame_ref=FrameRef(
            key="sim-forged",
            index=17,
            archival=True,
            shape=tuple(frame.data.shape),
            dtype=str(frame.data.dtype),
        ),
        purpose="edge_search_walk",
    )

    with pytest.raises(ValueError, match="driver-minted"):
        finalise_survey_evidence(
            (forged,),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )

    trusted = make_pending()
    record = finalise_survey_evidence(
        (trusted,),
        (_edge_observation(),),
        recipe="find_carrier_edge",
        direction_sigma_rad=0.2,
    )[0]

    assert record.frame_ref is not None
    assert record.frame_ref.key != "sim-forged"


def test_standalone_mint_attack_has_no_importable_factory() -> None:
    """A recipe cannot import an arbitrary-reference receipt constructor."""
    records = importlib.import_module("autoacem.observation.records")

    with pytest.raises(AttributeError, match="mint_archival"):
        _ = records._mint_archival_frame_receipt


def test_unregistered_opaque_receipt_cannot_finalise(make_pending) -> None:
    """Even a receipt-shaped object without an append signature is rejected."""
    trusted = make_pending()
    forged = object.__new__(type(trusted.frame_ref))

    with pytest.raises(ValueError, match="does not match"):
        finalise_survey_evidence(
            (PendingSurveyFrame(frame=trusted.frame, frame_ref=forged, purpose=trusted.purpose),),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )


def test_mutable_module_registry_cannot_register_a_forged_receipt() -> None:
    """No module global may turn a no-write opaque object into evidence."""
    store = importlib.import_module("autoacem.data.store")
    assert "_ARCHIVAL_APPEND_RECEIPTS" not in vars(store)
    assert "_ArchivalAppendSeal" not in vars(store)
    assert "_resolve_archival_append_receipt" not in vars(store)


def test_fabricated_signed_fields_cannot_finalise(make_pending) -> None:
    """Public archival fields and arbitrary bytes are not a valid HMAC receipt."""
    trusted = make_pending()
    forged = object.__new__(type(trusted.frame_ref))
    object.__setattr__(
        forged,
        "_ArchivalAppendReceipt__frame_ref",
        FrameRef(
            key="sim-forged",
            index=17,
            archival=True,
            shape=tuple(trusted.frame.data.shape),
            dtype=str(trusted.frame.data.dtype),
        ),
    )
    object.__setattr__(forged, "_ArchivalAppendReceipt__frame_identity", id(trusted.frame))
    object.__setattr__(forged, "_ArchivalAppendReceipt__frame_digest", b"fabricated")
    object.__setattr__(forged, "_ArchivalAppendReceipt__signature", b"fabricated")

    with pytest.raises(ValueError, match="does not match"):
        finalise_survey_evidence(
            (PendingSurveyFrame(frame=trusted.frame, frame_ref=forged, purpose=trusted.purpose),),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )


def test_copied_signed_fields_cannot_finalise_an_unregistered_receipt(make_pending) -> None:
    """A copied HMAC cannot validate a different receipt object's identity."""
    trusted = make_pending()
    forged = object.__new__(type(trusted.frame_ref))
    for field in (
        "_ArchivalAppendReceipt__frame_ref",
        "_ArchivalAppendReceipt__frame_identity",
        "_ArchivalAppendReceipt__frame_digest",
        "_ArchivalAppendReceipt__signature",
    ):
        object.__setattr__(forged, field, object.__getattribute__(trusted.frame_ref, field))

    with pytest.raises(ValueError, match="does not match"):
        finalise_survey_evidence(
            (PendingSurveyFrame(frame=trusted.frame, frame_ref=forged, purpose=trusted.purpose),),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )


def test_injected_receipt_resolver_cannot_finalise(make_pending) -> None:
    """A caller-supplied resolver must never become a receipt verifier."""
    trusted = make_pending()
    forged = object.__new__(type(trusted.frame_ref))
    with pytest.raises(AttributeError):
        object.__setattr__(forged, "_ArchivalAppendReceipt__resolver", lambda *_: None)

    with pytest.raises(ValueError, match="does not match"):
        finalise_survey_evidence(
            (PendingSurveyFrame(frame=trusted.frame, frame_ref=forged, purpose=trusted.purpose),),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )


@pytest.mark.parametrize("scan_rotation_rad", (None, 0.01))
def test_nonzero_or_unknown_scan_rotation_clears_direction_fields(
    scan_rotation_rad: float | None,
    make_pending,
) -> None:
    """Unverified image axes must not become a stage-direction claim."""
    pending = make_pending(scan_rotation_rad=scan_rotation_rad)

    record = finalise_survey_evidence(
        (pending,),
        (_edge_observation(),),
        recipe="find_carrier_edge",
        direction_sigma_rad=0.2,
    )[0]

    assert (record.inward_x, record.inward_y, record.direction_sigma_rad) == (None, None, None)


def test_invalid_edge_direction_clears_direction_fields(make_pending) -> None:
    """A classifier bug cannot publish a non-unit stage normal."""
    record = finalise_survey_evidence(
        (make_pending(),),
        (_edge_observation(direction=(3.0, 4.0)),),
        recipe="find_carrier_edge",
        direction_sigma_rad=0.2,
    )[0]

    assert (record.inward_x, record.inward_y, record.direction_sigma_rad) == (None, None, None)


def test_finalise_uses_each_declared_direction_sigma_in_order(make_pending) -> None:
    """Two child frames may honestly carry different directional uncertainty."""
    first = make_pending()
    second = make_pending()

    records = finalise_survey_evidence(
        (first, second),
        (_edge_observation(), _edge_observation()),
        recipe="find_carrier_edge",
        direction_sigma_rad=(0.1, None),
    )

    assert records[0].direction_sigma_rad == pytest.approx(0.1)
    assert (records[1].inward_x, records[1].inward_y, records[1].direction_sigma_rad) == (
        None,
        None,
        None,
    )


def test_finalise_rejects_missing_or_untrusted_receipts(make_pending) -> None:
    """Only a driver-returned archival identity can become replayable evidence."""
    pending = make_pending()
    missing = PendingSurveyFrame(frame=pending.frame, frame_ref=None, purpose=pending.purpose)
    ephemeral = PendingSurveyFrame(
        frame=pending.frame,
        frame_ref=FrameRef(
            key=pending.frame_ref.key,
            index=pending.frame_ref.index,
            archival=False,
            shape=pending.frame_ref.shape,
            dtype=pending.frame_ref.dtype,
        ),
        purpose=pending.purpose,
    )

    with pytest.raises(ValueError, match="driver-minted"):
        finalise_survey_evidence(
            (missing,), (_edge_observation(),), recipe="find_carrier_edge", direction_sigma_rad=0.2
        )
    with pytest.raises(ValueError, match="driver-minted"):
        finalise_survey_evidence(
            (ephemeral,),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )


def test_finalise_rejects_non_square_or_swapped_receipt_frame(make_pending) -> None:
    """A receipt names the driver-appended image, not a same-shaped substitute."""
    non_square = make_pending(shape=(16, 32))
    pending = make_pending()
    swapped = PendingSurveyFrame(
        frame=_frame(),
        frame_ref=pending.frame_ref,
        purpose=pending.purpose,
    )

    with pytest.raises(ValueError, match="square"):
        finalise_survey_evidence(
            (non_square,),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )
    with pytest.raises(ValueError, match="does not match"):
        finalise_survey_evidence(
            (swapped,),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )


def test_finalise_rejects_a_driver_receipt_after_metadata_changes(make_pending) -> None:
    """A mutable metadata extra cannot drift after the archive append."""
    pending = make_pending()
    pending.frame.metadata.extra["post_append_mutation"] = True

    with pytest.raises(ValueError, match="does not match"):
        finalise_survey_evidence(
            (pending,),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )


def test_finalise_rejects_a_driver_receipt_after_pixels_change(make_pending) -> None:
    """Evidence cannot claim the archived image after its in-memory pixels drift."""
    pending = make_pending()
    pending.frame.data[0, 0] += 1

    with pytest.raises(ValueError, match="does not match"):
        finalise_survey_evidence(
            (pending,),
            (_edge_observation(),),
            recipe="find_carrier_edge",
            direction_sigma_rad=0.2,
        )


def test_validate_ledger_rejects_duplicate_archival_identity_and_missing_link(make_pending) -> None:
    """Root evidence cannot repeat a stored frame or omit a claimed landmark."""
    record = finalise_survey_evidence(
        (make_pending(),),
        (_edge_observation(),),
        recipe="find_carrier_edge",
        direction_sigma_rad=0.2,
    )[0]
    duplicate = record.model_copy(update={"evidence_id": "survey:other:7"})

    with pytest.raises(ValueError, match="duplicate archival"):
        validate_survey_ledger((record, duplicate))
    with pytest.raises(ValueError, match="missing required"):
        validate_survey_ledger((record,), required_evidence_ids={"anchor"})


def test_validate_ledger_preserves_input_order_and_record_identity(make_pending) -> None:
    """A root digest sees acquisition order and the original frozen records."""
    first = finalise_survey_evidence(
        (make_pending(),),
        (_edge_observation(),),
        recipe="find_carrier_edge",
        direction_sigma_rad=0.2,
    )[0]
    second = finalise_survey_evidence(
        (make_pending(),),
        (_edge_observation(),),
        recipe="find_carrier_edge",
        direction_sigma_rad=0.2,
    )[0]

    ledger = validate_survey_ledger((second, first))

    assert ledger == (second, first)
    assert ledger[0] is second
    assert ledger[1] is first
