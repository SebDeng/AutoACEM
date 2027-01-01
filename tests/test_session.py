"""Work sessions: door, hidden tree, stores, scratch, moves, repair. Twin and tmp dirs only."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from autoacem.errors import SessionError
from autoacem.events import Event, EventBus
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition, utc_now
from autoacem.positions import PositionStore
from autoacem.session import (
    DOOR_SUFFIX,
    INTERNAL_DIR,
    LAYOUT_NAME,
    LEGACY_LAYOUT_NAME,
    RECENTS_CAP,
    RecentSessions,
    Session,
    door_stem,
    is_hidden,
    read_manifest,
)


def _frame() -> Frame:
    metadata = FrameMetadata(
        acquired_at=utc_now(),
        detector="HAADF",
        optical_mode=OpticalMode.STEM,
        field_of_view_m=2e-6,
        pixel_size_m=2e-6 / 8,
        defocus_m=0.0,
        dwell_time_s=1e-6,
        stage=StagePosition(x=0.0, y=0.0, z=0.0, alpha=0.0, beta=0.0),
        is_beam_blanked=False,
    )
    return Frame(data=np.ones((8, 8), dtype=np.uint16), metadata=metadata)


def _create(tmp_path: Path, name: str = "lamella 3", **kw) -> Session:
    return Session.create(
        tmp_path / "exp", name=name, operator="Zhang", sample="10GM04", site="twin", **kw
    )


def test_create_shows_one_visible_file_and_hides_the_rest(tmp_path: Path) -> None:
    session = _create(tmp_path)
    try:
        visible = [p for p in session.folder.iterdir() if not p.name.startswith(".")]
        assert visible == [session.door]
        assert session.door.name == f"lamella 3{DOOR_SUFFIX}"
        assert session.internal == session.folder / INTERNAL_DIR
        assert is_hidden(session.internal)
        manifest = read_manifest(session.door)
        assert manifest.name == "lamella 3" and manifest.operator == "Zhang"
        assert manifest.sample == "10GM04" and manifest.site == "twin"
        assert manifest.session_id == session.session_id and len(manifest.session_id) == 32
        assert manifest.format == "autoacem-session" and manifest.format_version == 1
    finally:
        session.close()


def test_the_door_is_compact_json_not_a_pretty_printed_document(tmp_path: Path) -> None:
    session = _create(tmp_path)
    session.close()
    text = session.door.read_text(encoding="utf-8")
    assert "\n" not in text.strip()
    assert json.loads(text)["format"] == "autoacem-session"


def test_open_by_door_and_by_folder_is_the_same_session(tmp_path: Path) -> None:
    created = _create(tmp_path)
    created.close()
    by_door = Session.open(created.door)
    by_folder = Session.open(created.folder)
    try:
        assert by_door.session_id == by_folder.session_id == created.session_id
        assert by_door.internal == created.internal
    finally:
        by_door.close()
        by_folder.close()


def test_stores_live_under_the_hidden_tree(tmp_path: Path) -> None:
    session = _create(tmp_path)
    try:
        key = session.datastore.put_frames("t", [_frame()])
        assert (session.internal / "acquisitions" / f"{key}.h5").is_file()
        assert session.positions.path == session.internal / "positions.json"
        assert session.layout_path == session.internal / LAYOUT_NAME
        assert session.figures_dir == session.internal / "figures"
        assert not (session.folder / "acquisitions").exists()
    finally:
        session.close()


def test_series_files_carry_the_session_identity(tmp_path: Path) -> None:
    session = _create(tmp_path)
    try:
        key = session.datastore.put_frames("t", [_frame()])
        with h5py.File(session.internal / "acquisitions" / f"{key}.h5", "r") as fh:
            assert fh.attrs["session_id"] == session.session_id
            assert fh.attrs["operator"] == "Zhang"
            assert fh.attrs["session_name"] == "lamella 3"
        ref = session.observation_ref()
        assert ref is not None and ref.session_id == session.session_id
        assert session.describe() == {
            "id": session.session_id,
            "name": "lamella 3",
            "operator": "Zhang",
            "folder": str(session.folder),
        }
    finally:
        session.close()


def test_two_doors_in_one_folder_is_an_error(tmp_path: Path) -> None:
    session = _create(tmp_path)
    session.close()
    shutil.copy(session.door, session.folder / f"copy{DOOR_SUFFIX}")
    with pytest.raises(SessionError, match="exactly one"):
        Session.open(session.folder)
    with pytest.raises(SessionError, match="exactly one"):
        Session.open(session.door)


def test_foreign_and_future_files_are_refused(tmp_path: Path) -> None:
    folder = tmp_path / "x"
    folder.mkdir()
    door = folder / f"x{DOOR_SUFFIX}"
    door.write_text('{"hello": "world"}', encoding="utf-8")
    with pytest.raises(SessionError, match="not an AutoACEM session"):
        Session.open(door)
    manifest = read_manifest(_create(tmp_path).door).model_dump(mode="json")
    manifest["format_version"] = 99
    door.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SessionError, match="newer AutoACEM"):
        Session.open(door)
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SessionError, match="not a session"):
        Session.open(tmp_path / "notes.txt")
    # A path that is simply not there says so, instead of describing the shape
    # a session file would have had: the usual case is a share that is offline.
    with pytest.raises(SessionError, match="no such session"):
        Session.open(tmp_path / "nowhere.txt")


def test_the_door_suffix_is_matched_whatever_its_case(tmp_path: Path) -> None:
    """Explorer and the file dialog happily produce ``X.ACEM``."""
    session = _create(tmp_path)
    session.close()
    upper = session.door.with_name(f"{session.door.stem}{DOOR_SUFFIX.upper()}")
    session.door.rename(upper)
    assert Session.resolve(upper) == upper


def test_a_filesystem_refusal_becomes_a_session_error(tmp_path: Path) -> None:
    """A read-only share is the usual case; every entry point must name it."""
    if sys.platform == "win32":
        pytest.skip("a read-only directory does not stop writes on Windows")
    if os.geteuid() == 0:
        pytest.skip("root ignores the read-only bit")
    readonly = tmp_path / "ro"
    readonly.mkdir()
    readonly.chmod(0o500)
    try:
        with pytest.raises(SessionError, match="cannot create session"):
            Session.create(readonly / "x", name="x", operator="o", site="twin")
    finally:
        readonly.chmod(0o700)


def test_open_warns_when_the_hidden_attribute_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session = _create(tmp_path)
    session.close()
    shutil.rmtree(session.internal)  # open() recreates and re-hides the tree
    monkeypatch.setattr("autoacem.session.hide_path", lambda path: False)
    with caplog.at_level(logging.WARNING, logger="autoacem.session"):
        reopened = Session.open(session.door)
    reopened.close()
    assert any("could not be hidden" in record.getMessage() for record in caplog.records)


def test_a_folder_without_a_door_names_the_repair(tmp_path: Path) -> None:
    session = _create(tmp_path)
    session.close()
    session.door.unlink()
    with pytest.raises(SessionError, match="repair"):
        Session.open(session.folder)


def test_scratch_is_the_data_root_with_todays_layout(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    session = Session.scratch(root)
    try:
        assert session.is_scratch and session.door is None and session.manifest is None
        key = session.datastore.put_frames("t", [_frame()])
        assert (root / "acquisitions" / f"{key}.h5").is_file()
        assert session.positions.path == root / "positions.json"
        assert session.layout_path == root / LAYOUT_NAME
        assert session.legacy_layout_path == root / LEGACY_LAYOUT_NAME
        assert session.attribution() == {}
        assert session.observation_ref() is None and session.describe() is None
        assert "session_id" not in session.datastore.file_attrs(key)
    finally:
        session.close()


def test_moving_the_whole_folder_breaks_nothing(tmp_path: Path) -> None:
    session = _create(tmp_path)
    key = session.datastore.put_frames("t", [_frame()])
    session.positions.add(PositionStore.bank("edge", "manual", 1e-6, 2e-6))
    session.close()

    moved = tmp_path / "share" / "renamed experiment"
    moved.parent.mkdir()
    shutil.move(str(session.folder), str(moved))
    (moved / f"lamella 3{DOOR_SUFFIX}").rename(moved / f"my door{DOOR_SUFFIX}")

    reopened = Session.open(moved)
    try:
        assert reopened.session_id == session.session_id
        assert reopened.datastore.exists(key)
        assert [p.label for p in reopened.positions.list()] == ["edge"]
    finally:
        reopened.close()


def test_events_flow_to_the_session_log_and_the_central_log(tmp_path: Path) -> None:
    bus = EventBus()
    seen: list[Event] = []
    bus.subscribe(seen.append)
    central = tmp_path / "site"
    session = _create(tmp_path, events=bus, central_root=central)
    bus.emit("test", "ping")
    session.close()

    kinds = [e.kind for e in seen]
    assert kinds[0] == "session.opened" and kinds[-1] == "session.closed"
    assert seen[0].payload["session_id"] == session.session_id
    for log in (session.internal / "logs" / "events.jsonl", central / "logs" / "events.jsonl"):
        lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        assert [line["kind"] for line in lines] == ["session.opened", "ping", "session.closed"]


def test_scratch_writes_one_log_not_two(tmp_path: Path) -> None:
    bus = EventBus()
    session = Session.scratch(tmp_path, events=bus)
    bus.emit("test", "ping")
    session.close()
    lines = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["kind"] for line in lines] == [
        "session.opened",
        "ping",
        "session.closed",
    ]


def test_close_is_idempotent_and_stops_the_sinks(tmp_path: Path) -> None:
    bus = EventBus()
    session = _create(tmp_path, events=bus)
    session.close()
    session.close()
    bus.emit("test", "after")
    lines = (session.internal / "logs" / "events.jsonl").read_text(encoding="utf-8")
    assert "after" not in lines and lines.count("session.closed") == 1


def test_create_refuses_a_non_empty_folder_and_blank_identity(tmp_path: Path) -> None:
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "notes.txt").write_text("x")
    with pytest.raises(SessionError, match="not empty"):
        Session.create(tmp_path / "busy", name="n", operator="o", site="s")
    with pytest.raises(SessionError, match="name"):
        Session.create(tmp_path / "a", name="  ", operator="o", site="s")
    with pytest.raises(SessionError, match="operator"):
        Session.create(tmp_path / "b", name="n", operator="", site="s")


def test_create_refuses_a_path_that_is_a_file(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_text("x")
    with pytest.raises(SessionError, match="not a directory"):
        Session.create(tmp_path / "file.txt", name="n", operator="o", site="s")


def test_door_stem_is_filename_safe() -> None:
    assert door_stem('a/b:c*"d?') == "a b c d"
    assert door_stem("   ") == "session"
    assert door_stem("trailing dots...") == "trailing dots"


def test_repair_rewrites_the_door_from_the_series_stamps(tmp_path: Path) -> None:
    session = _create(tmp_path)
    session.datastore.put_frames("t", [_frame()])
    session.close()
    session.door.unlink()

    door = Session.repair(session.folder, site="twin")

    assert door.suffix == DOOR_SUFFIX
    repaired = Session.open(door)
    try:
        assert repaired.session_id == session.session_id
        assert repaired.name == "lamella 3" and repaired.operator == "Zhang"
        assert "repaired" in repaired.manifest.notes
    finally:
        repaired.close()


def test_repair_refuses_when_there_is_nothing_or_disagreement(tmp_path: Path) -> None:
    empty = _create(tmp_path, name="empty")
    empty.close()
    empty.door.unlink()
    with pytest.raises(SessionError, match="no stamped series"):
        Session.repair(empty.folder, site="twin")

    a = Session.create(tmp_path / "a", name="a", operator="o", site="twin")
    key_a = a.datastore.put_frames("t", [_frame()])
    a.close()
    b = Session.create(tmp_path / "b", name="b", operator="o", site="twin")
    b.datastore.put_frames("t", [_frame()])
    shutil.copy(a.internal / "acquisitions" / f"{key_a}.h5", b.internal / "acquisitions")
    b.close()
    b.door.unlink()
    with pytest.raises(SessionError, match="disagree"):
        Session.repair(b.folder, site="twin")
    with pytest.raises(SessionError, match="already has a door"):
        Session.repair(a.folder, site="twin")


def test_peek_reads_the_manifest_without_touching_the_tree(tmp_path: Path) -> None:
    session = _create(tmp_path)
    session.close()
    shutil.rmtree(session.internal)
    assert Session.peek(session.door).session_id == session.session_id
    assert not session.internal.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="the hidden attribute is a Windows concept")
def test_the_internal_tree_has_the_windows_hidden_attribute(tmp_path: Path) -> None:
    import ctypes

    session = _create(tmp_path)
    session.close()
    attrs = ctypes.windll.kernel32.GetFileAttributesW(str(session.internal))
    assert attrs & 0x02


def test_recents_are_newest_first_deduplicated_and_capped(tmp_path: Path) -> None:
    recents = RecentSessions(tmp_path / "site" / "recent-sessions.json")
    doors = []
    for index in range(RECENTS_CAP + 5):
        session = Session.create(
            tmp_path / f"s{index:02d}", name=f"s{index:02d}", operator="o", site="t"
        )
        recents.touch(session)
        doors.append(session.door)
        session.close()
    listed = recents.load()
    assert len(listed) == RECENTS_CAP
    assert listed[0].door == doors[-1].resolve()
    assert doors[0].resolve() not in {e.door for e in listed}

    first_again = Session.open(doors[-3])
    recents.touch(first_again)
    first_again.close()
    listed = recents.load()
    assert listed[0].door == doors[-3].resolve()
    assert [e.door for e in listed].count(doors[-3].resolve()) == 1


def test_recents_ignore_scratch_forget_and_survive_corruption(tmp_path: Path) -> None:
    path = tmp_path / "recent-sessions.json"
    recents = RecentSessions(path)
    scratch = Session.scratch(tmp_path / "outputs")
    recents.touch(scratch)
    scratch.close()
    assert recents.load() == [] and not path.exists()

    session = _create(tmp_path)
    recents.touch(session)
    session.close()
    assert [e.name for e in recents.load()] == ["lamella 3"]
    recents.forget(session.door)
    assert recents.load() == []

    path.write_text("{not json", encoding="utf-8")
    assert recents.load() == []


def test_resolve_expands_a_tilde_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``run --session ~/exp/e.acem`` must work the same as the expanded path.

    Every other session-path consumer (the CLI's ``_check_session_*`` and
    ``_cmd_session_*`` helpers) calls ``Path(path).expanduser()`` itself, but
    ``resolve()`` is the one place every entry point — CLI, service, console —
    eventually funnels through, so it expands once, at the root.
    """
    session = _create(tmp_path)
    session.close()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows' expanduser() reads this

    assert Session.resolve(Path("~/exp")) == session.door
    assert Session.peek("~/exp").session_id == session.session_id


def test_engineering_store_lives_under_the_hidden_tree(tmp_path: Path) -> None:
    from autoacem.engineering import EngineeringRecord, Shape
    from autoacem.observation.records import FrameRef

    session = Session.create(tmp_path / "exp", name="lamella 3", operator="Zhang", site="twin")
    try:
        store = session.engineering
        assert store.folder == session.internal / "engineering"
        record = EngineeringRecord(
            reference=FrameRef(key="k", index=0, archival=True, shape=(8, 8), dtype="uint16"),
            field_of_view_m=2e-8,
            shapes=[Shape(kind="points", vertices=((0.0, 0.0),))],
        )
        store.save(record)
        assert (session.internal / "engineering" / f"{record.record_id}.json").is_file()
        assert session.engineering is store  # one instance per session
    finally:
        session.close()
    scratch = Session.scratch(tmp_path / "scratch")
    try:
        assert scratch.engineering.folder == tmp_path / "scratch" / "engineering"
    finally:
        scratch.close()


def test_a_session_records_the_twin_sample_it_was_given(tmp_path: Path) -> None:
    from autoacem.config import SampleSpec

    session = Session.create(tmp_path / "exp", name="mos2 day", operator="Zhang", site="t")
    assert session.manifest is not None and session.manifest.twin_sample is None
    session.record_twin_sample(SampleSpec(kind="mos2", seed=4, rotation_rad=0.2, repeats=(3, 2)))
    assert session.manifest.twin_sample == {
        **SampleSpec(kind="mos2", seed=4, rotation_rad=0.2, repeats=(3, 2)).model_dump(mode="json")
    }
    session.close()
    reopened = Session.open(session.door)
    assert reopened.manifest is not None
    assert reopened.manifest.twin_sample["kind"] == "mos2"
    assert reopened.manifest.twin_sample["seed"] == 4
    reopened.close()
    scratch = Session.scratch(tmp_path / "scratch")
    scratch.record_twin_sample(SampleSpec(kind="au_holey"))  # nowhere to write: a no-op
    assert scratch.manifest is None
    scratch.close()
