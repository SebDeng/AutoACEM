"""The Column Board panel, offscreen and twin-only.

The rendering assertions matter less than two behavioural ones: the board must
not touch the wire while a run owns the instrument, and it must never show a
value as current when it is not.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.instrument.types import OpticalMode, StagePosition, utc_now
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.panels import ColumnBoardPanel
from autoacem.status import (
    ColumnStatus,
    StatusEntry,
    read_column_status,
)


def _config(tmp_path: Path, **backend) -> SiteConfig:
    return SiteConfig(
        name="column-board",
        backend=TwinBackendConfig(seed=3, particle_count=20, **backend),
        data=DataConfig(root=tmp_path / "outputs"),
    )


@pytest.fixture()
def make_console(qtbot, tmp_path: Path):
    """Consoles that are released and destroyed before the next test.

    Same reasoning as tests/test_onsite_guards.py: a console holds a client and
    a store that only closeEvent releases, and leaving windows on the deferred
    deletion queue while later constructions restyle the whole application is
    what segfaults this suite on Linux.
    """
    from PySide6.QtWidgets import QApplication

    windows: list[ConsoleWindow] = []

    def _make(**backend) -> ConsoleWindow:
        window = ConsoleWindow(_config(tmp_path, **backend))
        qtbot.addWidget(window)
        windows.append(window)
        return window

    yield _make

    for window in windows:
        window._active_run_id = None
        window.close()
        window.deleteLater()
    QApplication.processEvents()


# -- the panel on its own ----------------------------------------------------


@pytest.fixture()
def twin():
    mic = TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10))
    yield mic
    mic.close()


def _board(qtbot, mic, **kwargs) -> ColumnBoardPanel:
    board = ColumnBoardPanel(
        lambda: read_column_status(mic, backend="twin", **kwargs)
    )
    qtbot.addWidget(board)
    return board


def test_the_board_shows_nothing_until_it_has_read(qtbot, twin) -> None:
    """It may not imply a state it has not established."""
    board = _board(qtbot, twin)
    assert board.status() is None
    assert "not read" in board._banner.text()


def test_a_read_fills_every_group(qtbot, twin) -> None:
    board = _board(qtbot, twin)
    board.refresh()
    status = board.status()
    assert status is not None
    for group in ("Session", "Column", "Specimen", "Detection"):
        # isHidden, not isVisible: nothing here is shown on screen, and
        # isVisible would only be reporting that.
        assert not board._groups[group].isHidden(), group
    assert "Vacuum" in board._rows["vacuum"][0].text()
    assert board._rows["vacuum"][1].text() == "Ready"


def test_a_run_stops_the_board_reading_the_column(qtbot, twin) -> None:
    """A hard rule, not a throttle. There is no lock in adapters/, and one
    client object is held by the run's worker thread: a GUI-thread read during
    a run is a second unsynchronised user of one socket.
    """
    reads: list[int] = []

    def counted():
        reads.append(1)
        return read_column_status(twin, backend="twin")

    board = ColumnBoardPanel(counted)
    qtbot.addWidget(board)
    board.refresh()
    assert len(reads) == 1

    board.set_running(True)
    board.refresh()
    board.refresh()
    assert len(reads) == 1, "the board must not touch the wire during a run"
    assert not board._read_button.isEnabled()

    board.set_running(False)
    board.refresh()
    assert len(reads) == 2


def test_a_held_board_says_so_and_keeps_the_timestamp(qtbot, twin) -> None:
    """Stale and locked render identically because the operator's correct
    action is identical: do not trust these numbers.
    """
    board = _board(qtbot, twin)
    board.refresh()
    assert "read" in board._banner.text()

    board.set_running(True)
    assert board._banner.text().startswith("HELD")
    assert "run in progress" in board._banner.text()
    # Every lamp drops to the dim role, whatever its own state.
    assert board._rows["vacuum"][0].objectName() == "colHeld"


def test_the_board_survives_a_column_that_answers_nothing(qtbot) -> None:
    mic = TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10))
    mic.close()
    board = _board(qtbot, mic)
    board.refresh()  # must not raise
    assert board._rows["vacuum"][0].objectName() == "colUnknown"


def test_an_indicator_carries_its_source_in_the_tooltip(qtbot, twin) -> None:
    """The board is also a note-taking surface: an operator reading a
    surprising value needs to know which attribute produced it.
    """
    board = _board(qtbot, twin)
    board.refresh()
    assert "vacuum.state" in board._rows["vacuum"][0].toolTip()


def test_the_footer_names_what_cannot_be_read(qtbot, twin) -> None:
    """A board whose missing rows are invisible cannot tell you what it is not
    telling you."""
    board = _board(qtbot, twin)
    assert "high tension" in board._footer.text()
    assert "No verified attribute path" in board._footer.toolTip()


# -- inside the console ------------------------------------------------------


def test_the_console_reads_the_column_at_build(qtbot, make_console) -> None:
    window = make_console()
    status = window._column_board.status()
    assert status is not None
    assert status.get("mode").value == "STEM"
    assert status.get("backend").state == "attention", "a twin is not the column"


def test_the_dock_sync_button_refreshes_the_board(qtbot, make_console) -> None:
    """The docs said it did and nothing was connected: after touching the
    vendor UI and pressing Sync, the dock showed new numbers and the board
    showed old ones, both green.
    """
    window = make_console()
    before = window._column_board.status().taken_at
    window._instrument_panel._sync_button.click()
    assert window._column_board.status().taken_at > before


def test_a_stale_reading_stops_being_green_without_any_wire_read(
    qtbot, make_console
) -> None:
    """The staleness rule was unreachable: _render ran only on refresh() and
    set_running(), so an hour-old reading still sat there green. The repaint
    timer that fixes it must cost zero round trips.
    """
    from datetime import timedelta

    window = make_console()
    board = window._column_board
    assert board._rows["vacuum"][0].objectName() == "colOk"

    reads: list[int] = []
    real_read = board._read
    board._read = lambda: (reads.append(1), real_read())[1]

    aged = board._status.taken_at - timedelta(hours=1)
    board._status = replace(board._status, taken_at=aged)
    board._render()  # what the repaint timer does

    assert board._banner.text().startswith("HELD")
    assert board._rows["vacuum"][0].objectName() == "colHeld"
    assert reads == [], "noticing staleness must not touch the instrument"


def test_a_row_the_latest_reading_omits_does_not_linger(qtbot) -> None:
    """Never render a value you did not just earn — including by leaving one
    on screen from a reading that no longer contains it.

    Driven from constructed readings rather than a live backend: every key the
    real reader emits is now unconditional, which is deliberate (an indicator
    that can vanish is one that can go stale invisibly). The renderer must
    still be right if that ever changes.
    """
    full = ColumnStatus(
        taken_at=utc_now(),
        backend="twin",
        entries=(
            StatusEntry("a", "Alpha", "Column", "ok", "one", "", "src"),
            StatusEntry("b", "Beta", "Column", "ok", "two", "", "src"),
        ),
    )
    trimmed = replace(full, entries=full.entries[:1])

    readings = [full, trimmed]
    board = ColumnBoardPanel(lambda: readings.pop(0))
    qtbot.addWidget(board)

    board.refresh()
    assert board._rows["b"][1].text() == "two"

    board.refresh()
    assert "b" not in board._rows, "a row the reading dropped must be dropped"
    assert board._rows["a"][1].text() == "one"


def test_a_refused_run_start_does_not_leave_the_board_locked(
    qtbot, make_console
) -> None:
    """Locking before the start and returning on RunConflictError left nothing
    that could ever unlock: no run id to poll, no poll timer, and the dock's
    Sync — the documented retry handle — locked with it.
    """
    from autoacem.service import RunConflictError

    window = make_console()
    window._confirm_mode_switch = lambda live, wanted: True

    def conflict(*_a, **_k):
        raise RunConflictError("another run owns the instrument")

    window._runs.start = conflict
    window._start_run("single_haadf", {"size_px": 32})

    assert window._column_board._running is False
    assert window._column_board._read_button.isEnabled()
    assert window._instrument_panel._sync_button.isEnabled()


def test_the_dock_and_the_cli_declare_the_same_stage_limits(qtbot, twin) -> None:
    """Two copies of the same numbers exist — the dock's table and the CLI's
    constant — and if they drift, `autoacem status` and the console disagree
    about the same instrument. Compare them, rather than checking that one
    obviously-out-of-range value trips both.
    """
    from autoacem.cli import _STAGE_LIMITS_SI
    from autoacem.qtui.panels import InstrumentPanel

    panel = InstrumentPanel(twin)
    qtbot.addWidget(panel)
    assert panel.declared_stage_limits() == pytest.approx(_STAGE_LIMITS_SI)


def test_the_board_and_the_dock_judge_the_stage_by_the_same_numbers(
    qtbot, make_console
) -> None:
    """If they disagreed, the board would call a stage position fine while the
    row for it sat disabled.
    """
    window = make_console()
    window._microscope.move_stage(StagePosition(x=1.5e-3))
    window._instrument_panel.sync()
    window._column_board.refresh()

    spin, _unit = window._instrument_panel._stage_spins["x"]
    assert not spin.isEnabled(), "the dock refuses to show a clamped value"
    assert window._column_board.status().get("stage").state == "attention"


def test_a_single_tilt_holder_reaches_the_board(qtbot, make_console) -> None:
    """The holder question the operator actually asks, answered without a
    holder read: it is inferred from the stage reporting no beta."""
    window = make_console(holder="single_tilt")
    entry = window._column_board.status().get("holder")
    assert entry.state == "ok"
    assert "single-tilt" in entry.value


def test_the_board_is_locked_for_the_duration_of_a_run(qtbot, make_console) -> None:
    window = make_console()
    window._confirm_mode_switch = lambda live, wanted: True
    window._start_run("single_haadf", {"size_px": 32, "dwell_time_s": 2e-7})
    assert window._column_board._running is True
    assert not window._column_board._read_button.isEnabled()
    qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)
    assert window._column_board._running is False


def test_the_board_re_reads_after_a_run(qtbot, make_console) -> None:
    """A run can leave the column changed — keep_on_success is the whole
    point — so the board must not still be showing the pre-run reading."""
    window = make_console()
    before = window._column_board.status().taken_at
    window._confirm_mode_switch = lambda live, wanted: True
    window._start_run("single_haadf", {"size_px": 32, "dwell_time_s": 2e-7})
    qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)
    assert window._column_board.status().taken_at > before


def test_the_board_reports_the_mode_the_column_is_actually_in(
    qtbot, make_console
) -> None:
    window = make_console()
    window._microscope.set_optical_mode(OpticalMode.TEM)
    window._column_board.refresh()
    assert window._column_board.status().get("mode").value == "TEM"
    # ...and does not editorialise: TEM is a normal state for a column.
    assert window._column_board.status().get("mode").state == "ok"
