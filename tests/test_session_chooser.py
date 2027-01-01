"""The session chooser: recents, new, open, scratch — driven without native dialogs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt

from autoacem.qtui.session_chooser import (
    NewSessionDialog,
    NewSessionValues,
    SessionChooser,
    create_session_from_values,
)
from autoacem.qtui.theme import DARK, LIGHT, _qss
from autoacem.session import RecentSessions, Session


def _recents(tmp_path: Path, count: int) -> tuple[RecentSessions, list[Path]]:
    recents = RecentSessions(tmp_path / "recent-sessions.json")
    doors = []
    for index in range(count):
        session = Session.create(tmp_path / f"s{index}", name=f"s{index}", operator="o", site="t")
        recents.touch(session)
        session.close()
        doors.append(session.door)
    return recents, doors


def test_recent_rows_open_their_door_newest_first(qtbot, tmp_path: Path) -> None:
    recents, doors = _recents(tmp_path, 2)
    chooser = SessionChooser(recents.load(), site="t", default_location=tmp_path)
    qtbot.addWidget(chooser)
    assert chooser.recent_list.count() == 2
    assert chooser.recent_list.item(0).text().startswith("s1")
    chooser.choose_recent(0)
    assert chooser.choice is not None
    assert chooser.choice.kind == "open" and chooser.choice.path == doors[1].resolve()


def test_a_stale_recent_is_disabled(qtbot, tmp_path: Path) -> None:
    recents, doors = _recents(tmp_path, 1)
    doors[0].unlink()
    chooser = SessionChooser(recents.load(), site="t", default_location=tmp_path)
    qtbot.addWidget(chooser)
    item = chooser.recent_list.item(0)
    assert not item.flags() & Qt.ItemFlag.ItemIsEnabled
    chooser.choose_recent(0)
    assert chooser.choice is None


def test_scratch_and_open_set_the_choice(qtbot, tmp_path: Path) -> None:
    chooser = SessionChooser([], site="t", default_location=tmp_path)
    qtbot.addWidget(chooser)
    chooser.choose_scratch()
    assert chooser.choice is not None and chooser.choice.kind == "scratch"
    assert chooser.choice.path is None

    chooser = SessionChooser([], site="t", default_location=tmp_path)
    qtbot.addWidget(chooser)
    session = Session.create(tmp_path / "x", name="x", operator="o", site="t")
    session.close()
    chooser.choose_open(session.door)
    assert chooser.choice is not None and chooser.choice.path == session.door


def test_new_creates_the_folder_under_the_chosen_location(qtbot, tmp_path: Path) -> None:
    values = NewSessionValues(
        name="lamella 3", operator="Zhang", sample="10GM04", notes="", location=tmp_path / "share"
    )
    door = create_session_from_values(values, site="t")
    assert door == tmp_path / "share" / "lamella 3" / "lamella 3.acem"
    assert Session.peek(door).sample == "10GM04"

    chooser = SessionChooser([], site="t", default_location=tmp_path)
    qtbot.addWidget(chooser)
    chooser.choose_new(values._replace(name="second"))
    assert chooser.choice is not None
    assert chooser.choice.path == tmp_path / "share" / "second" / "second.acem"


def test_new_reports_a_session_error_instead_of_choosing(qtbot, tmp_path: Path) -> None:
    (tmp_path / "share" / "taken").mkdir(parents=True)
    (tmp_path / "share" / "taken" / "x.txt").write_text("x")
    chooser = SessionChooser([], site="t", default_location=tmp_path)
    qtbot.addWidget(chooser)
    chooser.choose_new(
        NewSessionValues(
            name="taken", operator="o", sample="", notes="", location=tmp_path / "share"
        )
    )
    assert chooser.choice is None
    assert "not empty" in chooser.error_label.text()


def test_a_stale_recent_is_pruned_when_it_is_clicked(qtbot, tmp_path: Path) -> None:
    """Recents are the only list that can go stale on its own — the door is on
    the user's share. A row that is gone stays on the list forever unless the
    click that discovers it also drops it."""
    recents, doors = _recents(tmp_path, 2)
    doors[0].unlink()
    chooser = SessionChooser(
        recents.load(), site="t", default_location=tmp_path, recents_store=recents
    )
    qtbot.addWidget(chooser)
    chooser.choose_recent(1)  # newest first: row 1 is the missing s0
    assert chooser.choice is None
    assert [entry.door for entry in recents.load()] == [doors[1].resolve()]


def test_error_labels_read_as_errors_not_as_help_text(qtbot, tmp_path: Path) -> None:
    chooser = SessionChooser([], site="t", default_location=tmp_path)
    qtbot.addWidget(chooser)
    assert chooser.error_label.objectName() == "errorLabel"
    dialog = NewSessionDialog(site="t", default_location=tmp_path)
    qtbot.addWidget(dialog)
    assert dialog.error_label.objectName() == "errorLabel"
    assert "QLabel#errorLabel" in _qss(LIGHT)
    assert "QLabel#errorLabel" in _qss(DARK)
