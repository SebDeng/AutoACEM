"""Series are streamed, so an interrupted one is kept AND says it was cut short.

Before this, a stopped sweep archived whatever it had collected as an ordinary
complete series: the data survived, but a reader could not tell forty tiles of
a hundred-tile atlas from an atlas that was only ever meant to be forty. The
driver now owns the writer's lifetime and closes it with ``complete`` set from
whether the run actually finished.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import Frame, FrameMetadata, ScanSettings
from autoacem.observation import ObservationLog
from autoacem.observation.records import FrameRef
from autoacem.plans import Axis, PlanDriver, StashFrame, Stopped, sweep
from autoacem.recipes.engine import RecipeContext

SETTINGS = ScanSettings(size_px=32, dwell_time_s=1e-6)


def _stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, EventBus, RecipeContext]:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=80))
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    ctx = RecipeContext(
        microscope=twin,
        datastore=store,
        events=bus,
        data_keys=[],
        observation_log=ObservationLog(tmp_path),
        recipe_name="test",
        instrument_info=twin.describe(),
    )
    return twin, store, bus, ctx


def _sweep(values: list[float]) -> Any:
    return sweep(
        Axis.defocus(),
        values,
        settings=SETTINGS,
        detector="HAADF",
        key_prefix="focal-series",
        label="focal step",
    )


def _stash_one(frame: Frame, *, return_frame_ref: bool = False):
    receipt = yield StashFrame(
        prefix="survey",
        frame=frame,
        return_frame_ref=return_frame_ref,
    )
    return receipt


def _stash_two(first_frame: Frame, second_frame: Frame):
    first = yield StashFrame(prefix="survey", frame=first_frame, return_frame_ref=True)
    second = yield StashFrame(prefix="survey", frame=second_frame, return_frame_ref=True)
    return first, second


def test_stash_frame_can_return_driver_minted_archival_receipts(tmp_path: Path) -> None:
    """The driver returns opaque identities from one successfully appended series."""
    twin, store, _bus, ctx = _stack(tmp_path)
    first_frame, second_frame = twin.acquire_stem_frames(SETTINGS, ["HAADF", "DF-S"])

    first, second = PlanDriver(ctx).drive(_stash_two(first_frame, second_frame))

    assert first is not None
    assert second is not None
    assert not isinstance(first, FrameRef)
    assert not isinstance(second, FrameRef)
    assert (first.key, first.index, first.archival) == (second.key, 0, True)
    assert second.index == 1
    stored = store.get_frames(first.key)
    assert stored[first.index].data.shape == first.shape
    assert str(stored[second.index].data.dtype) == second.dtype
    twin.close()


def test_stash_frame_default_reply_remains_a_series_key(tmp_path: Path) -> None:
    """Existing plans still receive their backward-compatible series key string."""
    twin, _store, _bus, ctx = _stack(tmp_path)
    (frame,) = twin.acquire_stem_frames(SETTINGS, ["HAADF"])

    receipt = PlanDriver(ctx).drive(_stash_one(frame))

    assert isinstance(receipt, str)
    assert receipt.startswith("survey-")
    twin.close()


def test_stash_frame_receipt_is_none_for_a_dry_run(tmp_path: Path) -> None:
    """An outline cannot claim an archival identity it never appended."""
    twin, _store, _bus, ctx = _stack(tmp_path)
    (frame,) = twin.acquire_stem_frames(SETTINGS, ["HAADF"])

    receipt = PlanDriver(ctx, dry_run=True).drive(_stash_one(frame, return_frame_ref=True))

    assert receipt is None
    twin.close()


def test_twin_frames_report_explicit_zero_scan_rotation() -> None:
    """Twin scan/image axes are documented to coincide with stage axes."""
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=80))

    (frame,) = twin.acquire_stem_frames(SETTINGS, ["HAADF"])

    assert frame.metadata.scan_rotation_rad == 0.0
    unknown_basis = FrameMetadata.model_validate(
        frame.metadata.model_dump(exclude={"scan_rotation_rad"})
    )
    assert unknown_basis.scan_rotation_rad is None
    twin.close()


def test_a_finished_sweep_is_complete(tmp_path: Path) -> None:
    twin, store, _bus, ctx = _stack(tmp_path)
    result = PlanDriver(ctx).drive(_sweep([1e-8, 2e-8, 3e-8]))

    info = store.describe_series(result.key)
    assert info.count == 3
    assert info.archival is True
    assert info.complete is True
    twin.close()


def test_a_stopped_sweep_keeps_its_frames_and_says_it_was_cut_short(
    tmp_path: Path,
) -> None:
    twin, store, _bus, ctx = _stack(tmp_path)
    stop = threading.Event()
    marks = 0

    def watch(payload: dict[str, Any]) -> None:
        nonlocal marks
        if payload.get("kind") == "Mark":
            marks += 1
            if marks == 4:
                stop.set()

    driver = PlanDriver(ctx, stop=stop, progress=watch)
    with pytest.raises(Stopped):
        driver.drive(_sweep([i * 1e-8 for i in range(12)]))

    keys = [k for k in ctx._data_keys if k.startswith("focal-series-")]
    assert len(keys) == 1, "one series, opened once and closed once"
    info = store.describe_series(keys[0])
    assert info.count == 3, "the frames already acquired are on disk"
    assert info.complete is False, "and the reader can tell it was interrupted"
    assert len(store.get_frames(keys[0])) == 3
    twin.close()


def test_a_failed_sweep_also_closes_the_series_incomplete(tmp_path: Path) -> None:
    """Not just stops: anything that leaves the plan early must flag the series."""
    twin, store, _bus, ctx = _stack(tmp_path)
    driver = PlanDriver(ctx)

    def blows_up() -> Any:
        yield from _sweep([1e-8, 2e-8])
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        driver.drive(blows_up())

    keys = [k for k in ctx._data_keys if k.startswith("focal-series-")]
    info = store.describe_series(keys[0])
    assert info.count == 2
    assert info.complete is False
    twin.close()


def test_streamed_frames_are_banked_with_their_real_index(tmp_path: Path) -> None:
    """A streamed frame's observation must name its position in the finished
    file, not its position in the call that banked it."""
    twin, _store, _bus, ctx = _stack(tmp_path)
    result = PlanDriver(ctx).drive(_sweep([1e-8, 2e-8, 3e-8]))

    log = ctx._observation_log
    assert log is not None
    refs = [r.frame for r in log.recent(50) if r.frame.key == result.key]
    assert sorted(r.index for r in refs) == [0, 1, 2]
    assert all(r.archival for r in refs)
    twin.close()
