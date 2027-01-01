"""The observation plane: schema, rotating bank, engine harvest, HTTP tail.

Everything runs against the digital twin; the pair labels (corrector state
in frame metadata) are asserted on both the twin and the hybrid backend.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import InstrumentInfo, ScanSettings
from autoacem.observation import (
    FrameRef,
    ObservationLog,
    ObservationRecord,
    ObservationSource,
    iter_observations,
    load_frame,
    records_for_frames,
)
from autoacem.observation.records import ObservationSession
from autoacem.recipes import RECIPES
from autoacem.recipes.engine import Engine
from autoacem.service import create_app

_INFO = InstrumentInfo(vendor="AutoACEM", model="Digital Twin", backend="twin")


def _twin_records(
    count: int, *, session: ObservationSession | None = None
) -> list[ObservationRecord]:
    """Records built from real twin frames — the schema exercised end to end."""
    twin = TwinMicroscope(TwinBackendConfig(seed=5, particle_count=10))
    try:
        frames = twin.acquire_stem_frames(
            ScanSettings(size_px=16, dwell_time_s=1e-7), ["HAADF"] * count
        )
    finally:
        twin.close()
    return records_for_frames(
        frames,
        key="unit-test-key",
        archival=False,
        instrument=_INFO,
        source=ObservationSource(kind="recipe", recipe="unit_test"),
        session=session,
    )


# ------------------------------------------------------------------- the bank


def test_log_appends_and_reads_back(tmp_path: Path) -> None:
    log = ObservationLog(tmp_path)
    records = _twin_records(2)
    log.record(records)
    assert log.total == 2

    read_back = list(iter_observations(tmp_path))
    assert len(read_back) == 2
    assert read_back[0].frame.key == "unit-test-key"
    assert read_back[0].frame.index == 0
    assert read_back[1].frame.index == 1
    assert read_back[0].state.detector == "HAADF"
    # The pair label carries the corrector state.
    assert read_back[0].state.extra["aberrations"]["A1.x"] == pytest.approx(0.0)


def test_log_rotates_at_the_size_cap_and_the_reader_spans_banks(
    tmp_path: Path,
) -> None:
    log = ObservationLog(tmp_path, max_bytes=1)  # every batch rotates the last
    for _ in range(3):
        log.record(_twin_records(1))
    directory = tmp_path / "observations"
    rotated = list(directory.glob("observations-*.jsonl"))
    assert len(rotated) == 2  # two rotations, plus the live file
    assert (directory / "observations.jsonl").is_file()
    assert len(list(iter_observations(tmp_path))) == 3
    assert log.total == 3


def test_log_continues_an_existing_bank(tmp_path: Path) -> None:
    ObservationLog(tmp_path).record(_twin_records(2))
    reopened = ObservationLog(tmp_path)  # e.g. the next console session
    assert reopened.total == 2
    assert len(reopened.recent(10)) == 2
    reopened.record(_twin_records(1))
    assert reopened.total == 3


def test_reader_skips_malformed_lines(tmp_path: Path) -> None:
    log = ObservationLog(tmp_path)
    log.record(_twin_records(1))
    with (tmp_path / "observations" / "observations.jsonl").open(
        "a", encoding="utf-8"
    ) as fh:
        fh.write("{not json}\n")
    log.record(_twin_records(1))
    assert len(list(iter_observations(tmp_path))) == 2


def test_load_frame_returns_none_for_evicted_keys(tmp_path: Path) -> None:
    datastore = DataStore(tmp_path)
    record = _twin_records(1)[0]  # its key was never stored
    assert load_frame(record, datastore) is None


def test_records_carry_an_optional_session(tmp_path: Path) -> None:
    session = ObservationSession(session_id="5f1c", name="lamella 3", operator="Zhang")
    log = ObservationLog(tmp_path)
    log.record(_twin_records(1, session=session))
    log.record(_twin_records(1))  # unattributed, as scratch writes them
    stamped, plain = list(iter_observations(tmp_path))
    assert stamped.session == session
    assert plain.session is None


def test_a_bank_written_before_sessions_still_validates(tmp_path: Path) -> None:
    log = ObservationLog(tmp_path)
    log.record(_twin_records(1))
    line = (tmp_path / "observations" / "observations.jsonl").read_text(encoding="utf-8")
    assert '"session"' in line  # written as null by the new schema…
    legacy = json.loads(line.splitlines()[0])
    legacy.pop("session")  # …and absent in files written before it
    assert ObservationRecord.model_validate(legacy).session is None


# ------------------------------------------------------- the engine's harvest


def _engine(tmp_path: Path, microscope) -> tuple[Engine, DataStore, ObservationLog]:
    events = EventBus()
    datastore = DataStore(tmp_path / "outputs", events=events)
    log = ObservationLog(tmp_path / "outputs")
    return Engine(microscope, datastore, events, observation_log=log), datastore, log


def test_engine_banks_one_pair_per_stored_frame(tmp_path: Path) -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=30))
    engine, datastore, _log = _engine(tmp_path, twin)
    try:
        result = engine.run(RECIPES["single_haadf"](), {"size_px": 32})
    finally:
        twin.close()

    records = list(iter_observations(tmp_path / "outputs"))
    assert len(records) == 1
    record = records[0]
    assert record.schema_version == 1
    assert record.instrument.backend == "twin"
    assert record.source.kind == "recipe"
    assert record.source.recipe == "single_haadf"
    assert record.frame.key == result.data_keys[0]
    assert record.frame.archival is True
    assert tuple(record.frame.shape) == (32, 32)
    # The image side of the pair resolves to the actually stored frame,
    # and the state label matches its metadata exactly.
    frame = load_frame(record, datastore)
    assert frame is not None
    assert frame.data.shape == (32, 32)
    assert record.state == frame.metadata
    assert "aberrations" in record.state.extra


def test_harvest_failure_never_fails_the_run(tmp_path: Path) -> None:
    class _BrokenLog(ObservationLog):
        def record(self, records) -> None:
            raise OSError("disk full")

    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=10))
    events = EventBus()
    datastore = DataStore(tmp_path / "outputs", events=events)
    engine = Engine(
        twin, datastore, events, observation_log=_BrokenLog(tmp_path / "outputs")
    )
    try:
        result = engine.run(RECIPES["single_haadf"](), {"size_px": 16})
    finally:
        twin.close()
    assert result.succeeded is True
    assert datastore.exists(result.data_keys[0])


def test_engine_without_a_log_stays_silent(tmp_path: Path) -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=10))
    events = EventBus()
    datastore = DataStore(tmp_path / "outputs", events=events)
    engine = Engine(twin, datastore, events)
    try:
        engine.run(RECIPES["single_haadf"](), {"size_px": 16})
    finally:
        twin.close()
    assert not (tmp_path / "outputs" / "observations").exists()


# ------------------------------------------------------------- the pair label


def test_twin_frames_carry_the_corrector_state() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=5, particle_count=10))
    try:
        twin.set_control_value("A1.x", 4e-9)
        (frame,) = twin.acquire_stem_frames(
            ScanSettings(size_px=16, dwell_time_s=1e-7), ["HAADF"]
        )
    finally:
        twin.close()
    assert frame.metadata.extra["source"] == "twin"
    assert frame.metadata.extra["aberrations"]["A1.x"] == pytest.approx(4e-9)
    assert "C1" not in frame.metadata.extra["aberrations"]  # C1 = defocus_m


def test_hybrid_frames_are_stamped_with_the_twin_corrector() -> None:
    from autoacem.adapters.hybrid import HybridTwinMicroscope
    from autoacem.instrument.types import OpticalMode
    from test_hybrid_adapter import _CONFIG, _FakeInner

    inner = _FakeInner("inner", [], mode=OpticalMode.STEM, fov=2e-6, defocus=5e-7)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, particle_count=10))
    hybrid = HybridTwinMicroscope(_CONFIG, inner=inner, twin=twin)
    try:
        (frame,) = hybrid.acquire_stem_frames(
            ScanSettings(size_px=16, dwell_time_s=1e-7), ["HAADF"]
        )
    finally:
        hybrid.close()
    assert frame.metadata.extra["source"] == "hybrid"
    assert frame.metadata.extra["aberrations"]["A1.x"] == pytest.approx(0.0)
    assert np.array_equal(frame.data, inner.injected[0])


# ------------------------------------------------------------------- the HTTP


def _site_config(tmp_path: Path) -> SiteConfig:
    return SiteConfig(
        name="observation-twin",
        backend=TwinBackendConfig(seed=3, particle_count=50),
        data=DataConfig(root=tmp_path / "outputs"),
    )


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(_site_config(tmp_path))) as test_client:
        yield test_client


def test_observations_endpoint_serves_the_bounded_tail(
    client: TestClient, tmp_path: Path
) -> None:
    empty = client.get("/api/observations").json()
    assert empty == {"total": 0, "recent": []}

    response = client.post(
        "/api/runs", json={"recipe": "single_haadf", "params": {"size_px": 32}}
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        state = client.get(f"/api/runs/{run_id}").json()["state"]
        if state != "running":
            break
        time.sleep(0.02)
    assert state == "succeeded"

    payload = client.get("/api/observations?limit=10").json()
    assert payload["total"] == 1
    (record,) = payload["recent"]
    # `purpose` carries why the frame was acquired, so a reader can tell a
    # tuning probe from the witness frame that concluded the walk.
    assert record["source"] == {
        "kind": "recipe",
        "recipe": "single_haadf",
        "purpose": "survey",
    }
    assert record["state"]["detector"] == "HAADF"
    assert record["frame"]["shape"] == [32, 32]
    # And the on-disk bank agrees with the API.
    assert len(list(iter_observations(tmp_path / "outputs"))) == 1


def test_frame_ref_round_trips_through_json() -> None:
    ref = FrameRef(key="k", index=0, archival=True, shape=(64, 64), dtype="uint16")
    assert FrameRef.model_validate_json(ref.model_dump_json()) == ref


# ------------------------------------------------- durability and edge cases


def test_recent_zero_or_negative_returns_nothing(tmp_path: Path) -> None:
    log = ObservationLog(tmp_path)
    log.record(_twin_records(3))
    assert log.recent(0) == []
    assert log.recent(-5) == []
    assert len(log.recent(2)) == 2


def test_total_and_tail_survive_restart_after_rotation(tmp_path: Path) -> None:
    log = ObservationLog(tmp_path, max_bytes=1)  # every batch rotates the last
    for _ in range(3):
        log.record(_twin_records(1))
    reopened = ObservationLog(tmp_path, max_bytes=1)
    # `total` spans every rotated bank, not just the live file.
    assert reopened.total == 3
    # The tail is rebuilt from the newest bank(s): at least the latest records.
    assert len(reopened.recent(10)) >= 1


def test_same_second_rotations_stay_in_order(tmp_path: Path) -> None:
    log = ObservationLog(tmp_path, max_bytes=1)
    for _ in range(3):
        log.record(_twin_records(1))
    names = sorted(p.name for p in (tmp_path / "observations").glob("observations-*.jsonl"))
    # Zero-padded sequence suffixes keep lexical order == rotation order.
    assert [n.rsplit("-", 1)[-1] for n in names] == ["000.jsonl", "001.jsonl"]
    assert len(list(iter_observations(tmp_path))) == 3


def test_torn_final_line_is_quarantined_not_welded(tmp_path: Path) -> None:
    log = ObservationLog(tmp_path)
    log.record(_twin_records(1))
    live = tmp_path / "observations" / "observations.jsonl"
    with live.open("a", encoding="utf-8") as fh:
        fh.write('{"schema_version": 1, "recorded_')  # interrupted append
    log.record(_twin_records(1))
    # Both real records survive; the torn fragment is skipped, not welded
    # onto the next record.
    assert len(list(iter_observations(tmp_path))) == 2


def test_record_never_raises_when_rotation_is_blocked(tmp_path: Path) -> None:
    log = ObservationLog(tmp_path, max_bytes=1)
    log.record(_twin_records(1))
    live = tmp_path / "observations" / "observations.jsonl"
    with live.open("r", encoding="utf-8"):
        # A reader holds the live file open: on Windows the rotation rename
        # is refused (WinError 32). The write must land regardless.
        log.record(_twin_records(1))
    assert log.total == 2
    assert len(list(iter_observations(tmp_path))) == 2


def test_describe_failure_disables_harvest_not_the_run(tmp_path: Path) -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=10))

    class NoIdentity:
        def __getattr__(self, name):
            return getattr(twin, name)

        def describe(self):
            from autoacem.errors import AdapterError

            raise AdapterError("wire down at run start")

    events = EventBus()
    datastore = DataStore(tmp_path / "outputs", events=events)
    engine = Engine(
        NoIdentity(), datastore, events,
        observation_log=ObservationLog(tmp_path / "outputs"),
    )
    try:
        result = engine.run(RECIPES["single_haadf"](), {"size_px": 16})
    finally:
        twin.close()
    assert result.succeeded is True  # the run is untouched...
    assert list(iter_observations(tmp_path / "outputs")) == []  # ...only banking is off


def test_atlas_montage_is_not_banked_as_an_observation(tmp_path: Path) -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=30))
    engine, _datastore, _log = _engine(tmp_path, twin)
    try:
        result = engine.run(
            RECIPES["grid_atlas"](),
            {"rows": 2, "cols": 2, "size_px": 32, "dwell_time_s": 5e-7},
        )
    finally:
        twin.close()
    records = list(iter_observations(tmp_path / "outputs"))
    # Four genuine tile observations; the stitched map (fabricated state
    # label, duplicate pixels) is deliberately absent.
    assert len(records) == 4
    tile_keys = {r.frame.key for r in records}
    assert tile_keys == {result.summary["tiles_key"]}
    assert result.summary["map_key"] not in tile_keys
