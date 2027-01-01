"""Best-effort post-step observation for live recipe viewers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis import PendingSurveyFrame, verify_pending_survey_frames
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import Frame, OpticalMode, ScanSettings
from autoacem.plans import Acquire, Compute, Mark, Plan, PlanDriver, StashFrame
from autoacem.recipes.engine import Engine, Recipe, RecipeContext

_SETTINGS = ScanSettings(size_px=16, dwell_time_s=1e-6)


def _stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, EventBus, RecipeContext]:
    twin = TwinMicroscope(TwinBackendConfig(seed=71, particle_count=20))
    events = EventBus()
    store = DataStore(tmp_path, events=events)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=events,
        data_keys=[],
        recipe_name="observed-plan",
    )
    return twin, store, events, context


def _observed_plan() -> Any:
    yield Mark(label="ready", index=1, total=1)
    frames = yield Acquire(
        settings=_SETTINGS,
        detectors=("HAADF",),
        purpose="survey",
    )
    receipt = yield StashFrame(
        prefix="observer",
        frame=frames[0],
        return_frame_ref=True,
    )
    computed = yield Compute(label="publish", fn=lambda value: value + 1, args=(40,))
    return receipt, computed


def test_post_step_observer_sees_real_results_but_never_the_stash_receipt(
    tmp_path: Path,
) -> None:
    """Removing StashFrame sanitisation would leak its opaque authority token."""
    twin, store, _events, context = _stack(tmp_path)
    seen: list[tuple[object, object]] = []

    receipt, computed = PlanDriver(
        context,
        observe_step=lambda message, reply: seen.append((message, reply)),
    ).drive(_observed_plan())

    assert receipt is not None, "the plan itself still receives the real append receipt"
    assert computed == 41
    assert [type(message) for message, _reply in seen] == [
        Mark,
        Acquire,
        StashFrame,
        Compute,
    ]
    acquired_reply = seen[1][1]
    assert isinstance(acquired_reply, list)
    assert len(acquired_reply) == 1
    assert isinstance(acquired_reply[0], Frame)
    assert seen[2][1] is None
    assert seen[3][1] == 41
    key = context._data_keys[0]
    assert store.describe_series(key).count == 1
    twin.close()


def test_post_step_observer_failure_cannot_perturb_execution(tmp_path: Path) -> None:
    """A crashing GUI callback must not interrupt motion, compute, or archival."""
    twin, store, _events, context = _stack(tmp_path)

    def broken_observer(_message: object, _reply: object) -> None:
        raise RuntimeError("viewer crashed")

    receipt, computed = PlanDriver(context, observe_step=broken_observer).drive(_observed_plan())

    assert receipt is not None
    assert computed == 41
    assert store.describe_series(context._data_keys[0]).complete is True
    twin.close()


class _NoParams(BaseModel):
    pass


class _ObservedRecipe(Recipe):
    name = "observed_recipe"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def plan(self, params: _NoParams) -> Plan[dict[str, int]]:
        value = yield Compute(label="engine publish", fn=lambda: 17)
        return {"value": value}


def _receipt_is_valid(pending: PendingSurveyFrame) -> bool:
    try:
        refs = verify_pending_survey_frames((pending,))
    except ValueError:
        return False
    return len(refs) == 1


class _MutationProofRecipe(Recipe):
    name = "mutation_proof_recipe"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def plan(self, params: _NoParams) -> Plan[dict[str, int | bool]]:
        frames = yield Acquire(
            settings=_SETTINGS,
            detectors=("HAADF",),
            purpose="survey",
        )
        frame = frames[0]
        receipt = yield StashFrame(
            prefix="mutation-proof",
            frame=frame,
            return_frame_ref=True,
        )
        receipt_verified = yield Compute(
            label="verify mutation-proof receipt",
            fn=_receipt_is_valid,
            args=(
                PendingSurveyFrame(
                    frame=frame,
                    frame_ref=receipt,
                    purpose="mutation_attack",
                ),
            ),
        )
        pixel_sum = yield Compute(
            label="summarise mutation-proof pixels",
            fn=lambda data: int(np.asarray(data).sum()),
            args=(frame.data,),
        )
        return {
            "frames_received": len(frames),
            "pixel_sum": pixel_sum,
            "receipt_verified": receipt_verified,
        }


def test_engine_forwards_the_post_step_observer_to_its_plan_driver(tmp_path: Path) -> None:
    """Dropping Engine forwarding would leave real recipe viewers blind."""
    twin, store, events, _context = _stack(tmp_path)
    seen: list[tuple[object, object]] = []

    result = Engine(twin, store, events).run(
        _ObservedRecipe(),
        observe_step=lambda message, reply: seen.append((message, reply)),
    )

    assert result.summary == {"value": 17}
    assert len(seen) == 1
    message, reply = seen[0]
    assert isinstance(message, Compute)
    assert message.label == "engine publish"
    assert reply == 17
    twin.close()


def test_observer_mutation_cannot_change_recipe_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Viewer-owned values must not alias the plan's acquired evidence."""
    twin, store, events, _context = _stack(tmp_path)
    expected_pixels = np.arange(_SETTINGS.size_px**2, dtype=np.uint16).reshape(
        _SETTINGS.size_px,
        _SETTINGS.size_px,
    )
    original_acquire = twin.acquire_stem_frames

    def acquire_known_frame(settings: ScanSettings, detectors: Any) -> list[Frame]:
        frames = original_acquire(settings, detectors)
        assert len(frames) == 1
        return [Frame(data=expected_pixels.copy(), metadata=frames[0].metadata)]

    monkeypatch.setattr(twin, "acquire_stem_frames", acquire_known_frame)
    caplog.set_level(logging.ERROR, logger="autoacem.plans.driver")
    attacked: list[type[object]] = []
    compute_steps: list[tuple[Compute, object]] = []

    def mutate_observation(message: object, reply: object) -> None:
        if isinstance(message, Acquire):
            assert isinstance(reply, list)
            reply[0].data.fill(0)
            reply.append(Frame(data=np.zeros_like(reply[0].data), metadata=reply[0].metadata))
            attacked.append(Acquire)
        elif isinstance(message, StashFrame):
            message.frame.data.fill(np.iinfo(message.frame.data.dtype).max)
            attacked.append(StashFrame)
        elif isinstance(message, Compute):
            compute_steps.append((message, reply))

    try:
        result = Engine(twin, store, events).run(
            _MutationProofRecipe(),
            observe_step=mutate_observation,
        )
    finally:
        twin.close()

    assert attacked == [Acquire, StashFrame]
    assert [message.label for message, _reply in compute_steps] == [
        "verify mutation-proof receipt",
        "summarise mutation-proof pixels",
    ]
    assert [reply for _message, reply in compute_steps] == [True, 32640]
    for message, _reply in compute_steps:
        assert message.args == ()
        assert dict(message.kwargs) == {}
        assert message.fn() is None
    assert not [
        record
        for record in caplog.records
        if record.name == "autoacem.plans.driver" and record.levelno >= logging.ERROR
    ]
    assert result.summary == {
        "frames_received": 1,
        "pixel_sum": 32640,
        "receipt_verified": True,
    }
    archived = list(store.read_frames(result.data_keys[0]))
    assert len(archived) == 1
    np.testing.assert_array_equal(archived[0].data, expected_pixels)
