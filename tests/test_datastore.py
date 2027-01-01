"""DataStore tests: streaming archival HDF5, ephemeral tier and eviction, keys, events."""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from autoacem.data.store import DataStore, SeriesWriter
from autoacem.errors import DataStoreError
from autoacem.events import Event, EventBus
from autoacem.instrument.types import (
    Frame,
    FrameMetadata,
    OpticalMode,
    StagePosition,
    utc_now,
)

KEY_SUFFIX_RE = re.compile(r"-\d{8}T\d{6}-[0-9a-f]{6}$")


def _metadata(index: int = 0, detector: str = "HAADF") -> FrameMetadata:
    return FrameMetadata(
        acquired_at=utc_now(),
        detector=detector,
        optical_mode=OpticalMode.STEM,
        field_of_view_m=2e-6,
        pixel_size_m=2e-6 / 32,
        defocus_m=1e-6,
        dwell_time_s=1e-6,
        stage=StagePosition(x=0.0, y=0.0, z=0.0, alpha=0.0, beta=0.0),
        is_beam_blanked=False,
        extra={"index": index, "note": "unit-test"},
    )


def _uint16_frame(index: int) -> Frame:
    rng = np.random.default_rng(index)
    data = rng.integers(0, 2**16, size=(32, 32), dtype=np.uint16)
    data[0, 0] = 0
    data[0, 1] = 65535
    return Frame(data=data, metadata=_metadata(index))


def test_archival_round_trip_preserves_data_and_metadata(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    frames = [_uint16_frame(0), _uint16_frame(1)]
    key = store.put_frames("roundtrip", frames, archival=True)
    assert key.startswith("roundtrip-")
    assert KEY_SUFFIX_RE.search(key)
    assert (tmp_path / "acquisitions" / f"{key}.h5").is_file()
    assert store.exists(key)
    loaded = store.get_frames(key)
    assert len(loaded) == 2
    for original, back in zip(frames, loaded, strict=True):
        assert back.data.dtype == original.data.dtype
        assert np.array_equal(back.data, original.data)
        assert back.metadata == original.metadata


def test_archival_survives_new_store_instance(tmp_path: Path) -> None:
    key = DataStore(tmp_path).put_frames("persist", [_uint16_frame(5)])
    fresh = DataStore(tmp_path)
    assert fresh.exists(key)
    assert key in fresh.list_keys()
    (frame,) = fresh.get_frames(key)
    assert np.array_equal(frame.data, _uint16_frame(5).data)


def test_archival_preserves_float_dtype_bits(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    data = np.linspace(0.0, np.pi, 32 * 32).reshape(32, 32).astype(np.float64)
    key = store.put_frames("floaty", [Frame(data=data, metadata=_metadata())])
    (loaded,) = store.get_frames(key)
    assert loaded.data.dtype == np.float64
    assert np.array_equal(loaded.data, data)


def test_ephemeral_round_trip_leaves_no_file(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    frames = [_uint16_frame(2)]
    key = store.put_frames("probe", frames, archival=False)
    assert store.exists(key)
    assert key in store.list_keys()
    (loaded,) = store.get_frames(key)
    assert np.array_equal(loaded.data, frames[0].data)
    assert loaded.metadata == frames[0].metadata
    assert not (tmp_path / "acquisitions" / f"{key}.h5").exists()


def test_ephemeral_evicts_oldest_beyond_capacity(tmp_path: Path) -> None:
    store = DataStore(tmp_path, ephemeral_capacity=2)
    k1 = store.put_frames("evict", [_uint16_frame(1)], archival=False)
    k2 = store.put_frames("evict", [_uint16_frame(2)], archival=False)
    k3 = store.put_frames("evict", [_uint16_frame(3)], archival=False)
    assert not store.exists(k1)
    assert k1 not in store.list_keys()
    assert store.exists(k2)
    assert store.exists(k3)
    assert len(store.get_frames(k3)) == 1


def test_keys_are_unique_for_rapid_puts(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    keys = [store.put_frames("burst", [_uint16_frame(i)], archival=False) for i in range(8)]
    assert len(set(keys)) == 8


def test_exists_false_for_unknown_key(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    assert store.exists("no-such-key") is False


def test_list_keys_spans_both_tiers(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    archival_key = store.put_frames("arch", [_uint16_frame(1)], archival=True)
    ephemeral_key = store.put_frames("ephe", [_uint16_frame(2)], archival=False)
    keys = store.list_keys()
    assert archival_key in keys
    assert ephemeral_key in keys


def test_put_frames_emits_data_stored_event(tmp_path: Path) -> None:
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(events.append)
    store = DataStore(tmp_path, events=bus)
    key = store.put_frames("evented", [_uint16_frame(0)], archival=True)
    stored = [e for e in events if e.kind == "data.stored"]
    assert len(stored) == 1
    payload = stored[0].payload
    assert payload["key"] == key
    assert payload["archival"] is True
    assert "frames" in payload


def test_list_keys_archival_only_excludes_the_ram_tier(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    real = store.put_frames("single-haadf", [_uint16_frame(0)], archival=True)
    probe = store.put_frames("autofocus-probe", [_uint16_frame(1)], archival=False)
    assert set(store.list_keys()) == {real, probe}
    # The disk tier alone: what galleries and archive listings should show.
    assert store.list_keys(archival_only=True) == [real]


# --------------------------------------------------------------------------
# Streaming archival writes (peak RAM must be one frame)
# --------------------------------------------------------------------------


def _write_legacy_file(path: Path, frames: list[Frame]) -> None:
    """Reproduce the legacy one-dataset-per-frame layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as fh:
        for i, frame in enumerate(frames):
            ds = fh.create_dataset(f"frame_{i:03d}", data=frame.data)
            ds.attrs["metadata"] = frame.metadata.model_dump_json()


def test_open_series_streams_frames_and_round_trips(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    frames = [_uint16_frame(i) for i in range(5)]
    with store.open_series("series") as writer:
        key = writer.key
        assert key.startswith("series-")
        for frame in frames:
            writer.append(frame)
        assert writer.count == 5

    loaded = store.read_frames(key)
    assert len(loaded) == 5
    for original, back in zip(frames, loaded, strict=True):
        assert back.data.dtype == original.data.dtype
        assert np.array_equal(back.data, original.data)
        assert back.metadata == original.metadata


def test_series_dataset_is_chunked_and_growable(tmp_path: Path) -> None:
    """The structural guarantee behind bounded peak memory."""
    store = DataStore(tmp_path)
    with store.open_series("shape") as writer:
        key = writer.key
        writer.append(_uint16_frame(0))

    with h5py.File(tmp_path / "acquisitions" / f"{key}.h5", "r") as fh:
        frames = fh["frames"]
        assert frames.chunks is not None  # chunked: appends never rewrite the file
        assert frames.maxshape[0] is None  # resizable: the series has no fixed length
        assert frames.shape == (1, 32, 32)
        assert fh.attrs["layout"] == "series/1"
        assert bool(fh.attrs["complete"]) is True


def test_put_frames_uses_the_streaming_path(tmp_path: Path) -> None:
    """One archival write path: put_frames produces the series layout too."""
    store = DataStore(tmp_path)
    key = store.put_frames("convenience", [_uint16_frame(0), _uint16_frame(1)])
    with h5py.File(tmp_path / "acquisitions" / f"{key}.h5", "r") as fh:
        assert fh.attrs["layout"] == "series/1"
        assert fh["frames"].shape == (2, 32, 32)


def test_read_frames_selects_along_the_frame_axis(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    frames = [_uint16_frame(i) for i in range(6)]
    key = store.put_frames("select", frames)

    (single,) = store.read_frames(key, 2)
    assert np.array_equal(single.data, frames[2].data)

    (last,) = store.read_frames(key, -1)
    assert np.array_equal(last.data, frames[5].data)

    sliced = store.read_frames(key, slice(1, 5, 2))
    assert [f.metadata.extra["index"] for f in sliced] == [1, 3]

    picked = store.read_frames(key, [4, 0])
    assert [f.metadata.extra["index"] for f in picked] == [4, 0]

    assert len(store.read_frames(key)) == 6


def test_read_array_reads_a_sub_window_without_the_series(tmp_path: Path) -> None:
    """A preview reads a slice of a series, never the whole of it."""
    store = DataStore(tmp_path)
    frames = [_uint16_frame(i) for i in range(4)]
    key = store.put_frames("preview", frames)

    preview = store.read_array(key, np.s_[0, :8, :8])
    assert preview.shape == (8, 8)
    assert np.array_equal(preview, frames[0].data[:8, :8])

    whole = store.read_array(key)
    assert whole.shape == (4, 32, 32)


def test_describe_series_reports_shape_without_reading_pixels(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    key = store.put_frames("described", [_uint16_frame(i) for i in range(3)])
    info = store.describe_series(key)
    assert info.key == key
    assert info.count == 3
    assert info.frame_shape == (32, 32)
    assert info.dtype == "uint16"
    assert info.archival is True
    assert info.complete is True


def test_series_refuses_mixed_frame_shapes(tmp_path: Path) -> None:
    """A stitched map belongs under its own key, not appended to its tiles."""
    store = DataStore(tmp_path)
    odd = Frame(data=np.zeros((8, 8), dtype=np.uint16), metadata=_metadata())
    with store.open_series("mixed") as writer:
        writer.append(_uint16_frame(0))
        with pytest.raises(DataStoreError, match="shape"):
            writer.append(odd)


def test_series_refuses_mixed_dtypes(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    floaty = Frame(data=np.zeros((32, 32), dtype=np.float32), metadata=_metadata())
    with store.open_series("dtypes") as writer:
        writer.append(_uint16_frame(0))
        with pytest.raises(DataStoreError, match="uint16"):
            writer.append(floaty)


def test_interrupted_series_keeps_what_was_written(tmp_path: Path) -> None:
    """40 of 100 tiles beats nothing — but readers must see it was cut short."""
    store = DataStore(tmp_path)
    key = None
    with pytest.raises(RuntimeError), store.open_series("interrupted") as writer:
        key = writer.key
        writer.append(_uint16_frame(0))
        writer.append(_uint16_frame(1))
        raise RuntimeError("acquisition aborted")

    assert key is not None
    assert store.exists(key)
    assert len(store.read_frames(key)) == 2
    assert store.describe_series(key).complete is False


def test_append_after_close_is_refused(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    writer = store.open_series("closed")
    writer.append(_uint16_frame(0))
    writer.close()
    with pytest.raises(DataStoreError, match="closed"):
        writer.append(_uint16_frame(1))


def test_close_is_idempotent_and_emits_one_event(tmp_path: Path) -> None:
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(events.append)
    store = DataStore(tmp_path, events=bus)

    writer = store.open_series("once")
    writer.append(_uint16_frame(0))
    writer.close()
    writer.close()

    stored = [e for e in events if e.kind == "data.stored"]
    assert len(stored) == 1
    assert stored[0].payload == {
        "key": writer.key,
        "frames": 1,
        "archival": True,
        "complete": True,
    }


def test_empty_series_is_readable_and_listed(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    with store.open_series("empty") as writer:
        key = writer.key
    assert store.exists(key)
    assert store.read_frames(key) == []
    assert store.describe_series(key).count == 0


# --------------------------------------------------------------------------
# Backward compatibility with the pre-streaming layout
# --------------------------------------------------------------------------


def test_legacy_per_frame_layout_still_reads(tmp_path: Path) -> None:
    """Archived files use this layout; galleries must not break."""
    store = DataStore(tmp_path)
    frames = [_uint16_frame(i) for i in range(3)]
    _write_legacy_file(tmp_path / "acquisitions" / "legacy-20260816T120000-abcdef.h5", frames)
    key = "legacy-20260816T120000-abcdef"

    assert key in store.list_keys()
    loaded = store.get_frames(key)
    assert len(loaded) == 3
    for original, back in zip(frames, loaded, strict=True):
        assert np.array_equal(back.data, original.data)
        assert back.metadata == original.metadata


def test_legacy_layout_supports_selection_and_description(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    frames = [_uint16_frame(i) for i in range(4)]
    _write_legacy_file(tmp_path / "acquisitions" / "old-20260816T120000-abcdef.h5", frames)
    key = "old-20260816T120000-abcdef"

    (one,) = store.read_frames(key, 2)
    assert one.metadata.extra["index"] == 2
    assert store.read_array(key, np.s_[1, :4, :4]).shape == (4, 4)
    info = store.describe_series(key)
    assert (info.count, info.frame_shape, info.complete) == (4, (32, 32), True)


def test_missing_key_raises_key_error_on_every_read_path(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    for call in (store.read_frames, store.read_array, store.describe_series):
        with pytest.raises(KeyError):
            call("no-such-key")


# --------------------------------------------------------------------------
# The ephemeral tier answers the same read API
# --------------------------------------------------------------------------


def test_ephemeral_tier_supports_the_full_read_api(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    frames = [_uint16_frame(i) for i in range(3)]
    key = store.put_frames("probe", frames, archival=False)

    (one,) = store.read_frames(key, 1)
    assert one.metadata.extra["index"] == 1
    assert store.read_array(key, np.s_[0, :4, :4]).shape == (4, 4)
    info = store.describe_series(key)
    assert (info.count, info.archival, info.frame_shape) == (3, False, (32, 32))


def test_put_artifact_writes_a_key_named_sidecar(tmp_path: Path) -> None:
    """Non-frame artifacts (the survey-map SVG) live beside the h5 series
    under the same key discipline, invisible to frame-key listings."""
    store = DataStore(tmp_path)
    key = store.put_artifact("survey-map", "svg", b"<svg/>")
    assert key.startswith("survey-map-")
    assert KEY_SUFFIX_RE.search(key)
    path = tmp_path / "acquisitions" / f"{key}.svg"
    assert path.read_bytes() == b"<svg/>"
    assert key not in store.list_keys()


# --------------------------------------------------------------------------
# Session attributes and relocation by key (work sessions foundation)
# --------------------------------------------------------------------------


def test_series_files_carry_the_store_attrs(tmp_path: Path) -> None:
    store = DataStore(tmp_path, attrs={"session_id": "abc123", "operator": "Ada"})
    key = store.put_frames("t", [Frame(np.zeros((4, 4), dtype=np.uint16), _metadata())])

    with h5py.File(tmp_path / "acquisitions" / f"{key}.h5", "r") as fh:
        assert fh.attrs["session_id"] == "abc123"
        assert fh.attrs["operator"] == "Ada"
    attrs = store.file_attrs(key)
    assert attrs["session_id"] == "abc123"
    assert attrs["layout"] == "series/1"  # existing markers still visible


def test_per_series_attrs_are_merged_over_the_sessions(tmp_path: Path) -> None:
    """A dataset labels itself with what no single frame could carry."""
    store = DataStore(tmp_path, attrs={"session_id": "abc123", "operator": "Ada"})
    with store.open_series("fourd", attrs={"scan_shape": "16x16", "operator": "Bo"}) as writer:
        key = writer.key
        writer.append(Frame(np.zeros((4, 4), dtype=np.uint16), _metadata()))
    attrs = store.file_attrs(key)
    assert attrs["scan_shape"] == "16x16"
    assert attrs["operator"] == "Bo"  # the series' own wins over the session's
    assert attrs["session_id"] == "abc123"  # and the rest of the session survives


@pytest.mark.parametrize("reserved", ["layout", "complete"])
def test_the_stores_own_markers_cannot_be_written_by_a_caller(
    tmp_path: Path, reserved: str
) -> None:
    """A file that lies about its own layout is unreadable by the code that wrote it.

    ``complete`` would self-heal on close; ``layout`` would not — a series
    stamped with anything else is parsed as a foreign layout, or not at all.
    So the pair is refused at the door rather than silently dropped: a caller
    that thinks it labelled its dataset must not be told it succeeded.
    """
    store = DataStore(tmp_path)
    with pytest.raises(ValueError) as caught:
        store.open_series("fourd", attrs={reserved: "nonsense"})
    assert reserved in str(caught.value) and "reserved" in str(caught.value)
    # And the refusal costs nothing: no key was burned, no file was made.
    assert not list((tmp_path / "acquisitions").glob("*.h5"))

    # Belt to that pair of braces: the writer stamps the store's markers
    # AFTER the attributes it was handed, so even a reserved name that
    # reached it past the refusal above cannot shadow them. Built directly,
    # because that is the only way to hand it one.
    key = store._new_key("fourd")
    with SeriesWriter(store, key, store._archival_path(key), attrs={reserved: "nonsense"}):
        pass
    with h5py.File(tmp_path / "acquisitions" / f"{key}.h5", "r") as fh:
        assert fh.attrs["layout"] == "series/1"
        assert bool(fh.attrs["complete"]) is True  # not the string it was handed


def test_a_store_without_attrs_writes_no_session_stamp(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    key = store.put_frames("t", [Frame(np.zeros((4, 4), dtype=np.uint16), _metadata())])
    assert "session_id" not in store.file_attrs(key)


def test_a_series_moved_inside_the_root_is_still_found_by_key(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    key = store.put_frames("t", [Frame(np.ones((4, 4), dtype=np.uint16), _metadata())])
    source = tmp_path / "acquisitions" / f"{key}.h5"
    moved = tmp_path / "misplaced" / "deeper" / f"{key}.h5"
    moved.parent.mkdir(parents=True)
    source.rename(moved)

    assert store.exists(key)
    (frame,) = store.get_frames(key)
    assert frame.data.sum() == 16
    assert store.read_array(key, np.s_[0, :2, :2]).shape == (2, 2)


def test_a_missing_key_is_still_a_key_error(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    assert not store.exists("single-haadf-20260101T000000-abcdef")
    with pytest.raises(KeyError):
        store.get_frames("single-haadf-20260101T000000-abcdef")
