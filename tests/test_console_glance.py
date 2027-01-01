"""The glance line, the log drawer, the folded column board and the ⓘ inspector."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDockWidget

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.events import Event
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.panels.status_strip import LogStrip, StatusSegment
from compute_helpers import local_compute_config, store_fourd


def _event(kind: str, **payload) -> Event:
    return Event(time=datetime.now(UTC), source="test", kind=kind, payload=payload)


def test_the_log_strip_counts_unread_only_while_the_drawer_is_shut(qtbot) -> None:
    strip = LogStrip()
    qtbot.addWidget(strip)
    assert strip.unread == 0 and strip._badge.isHidden()
    strip.append_event(_event("recipe.started", name="single_haadf"))
    strip.append_event(_event("compute.task.queued", task_id="ptyrad-1"))
    assert strip.unread == 2 and strip._badge.text() == "2 new"
    assert strip._last.text().endswith("compute.task.queued  ptyrad-1")
    strip.set_drawer_open(True)
    assert strip.unread == 0 and strip._badge.isHidden() and strip._handle.text() == "▾ Log"
    strip.append_event(_event("data.stored"))
    assert strip.unread == 0  # open drawer: nothing is unread
    strip.set_drawer_open(False)
    assert strip._handle.text() == "▸ Log"


def test_a_status_segment_restyles_by_role_and_clicks_through(qtbot) -> None:
    segment = StatusSegment("x")
    qtbot.addWidget(segment)
    hits: list[bool] = []
    segment.clicked.connect(lambda: hits.append(True))
    segment.set_state("● Column answering", "colOk", tooltip="read 12:00")
    assert segment.objectName() == "colOk" and segment.toolTip() == "read 12:00"
    segment.set_state("plain")
    assert segment.objectName() == "statusSegment"
    qtbot.mouseClick(segment, __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.MouseButton.LeftButton)
    assert hits == [True]


def test_the_console_folds_the_column_board_and_says_its_verdict_in_one_line(qtbot, tmp_path: Path) -> None:
    config = SiteConfig(name="t", backend=TwinBackendConfig(seed=7), data=DataConfig(root=tmp_path / "d"))
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        # One dock on the right, none for Column, Metadata or a standing Log.
        names = {d.objectName() for d in window.findChildren(QDockWidget)}
        assert "instrumentDock" in names and "logDock" in names
        assert not names & {"columnDock", "metadataDock"}
        assert window._log_dock.isHidden()
        stack = window._instrument_stack
        assert not stack.expanded
        text = stack.summary_text()
        assert text.startswith(("●", "▲", "○")) and "Column" in text and "read " in text
        short = window._column_segment.text()
        assert short.startswith(("●", "▲", "○")) and "Column:" in short and "read " not in short
        # The status-bar segment unfolds the board.
        window._column_segment.clicked.emit()
        assert stack.expanded and window._column_board.isVisibleTo(window)
        stack.set_expanded(False)
        assert not stack.expanded
        # The strip's handle opens and closes the drawer, and the badge follows.
        window._log_strip.append_event(_event("recipe.started"))
        assert window._log_strip.unread >= 1
        window._log_strip.toggle_requested.emit()
        assert not window._log_dock.isHidden()
        window.show()
        qtbot.wait(20)
        assert window._log_strip.unread == 0
        window._log_strip.toggle_requested.emit()
        assert window._log_dock.isHidden()
        # Without a compute plane the GPU and task segments stay out of the way.
        assert window._gpu_segment.isHidden() and window._tasks_segment.isHidden()
    finally:
        window.close()


def test_the_frames_metadata_is_the_windows_own_inspector(qtbot, tmp_path: Path) -> None:
    config = SiteConfig(name="t", backend=TwinBackendConfig(seed=7), data=DataConfig(root=tmp_path / "d"))
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        workspace = window._workspace_tabs.current_workspace()
        panel = workspace.panels()[0]
        assert not panel.metadata_visible() and not panel._info_button.isChecked()
        window._start_run("single_haadf", {"size_px": 32, "dwell_time_s": 2e-7})
        deadline = time.time() + 60
        while time.time() < deadline and window._active_run_id is not None:
            qtbot.wait(50)
        shown = workspace.selected_panel()
        assert shown.metadata_view._tree.topLevelItemCount() > 0  # current even while hidden
        shown._info_button.click()
        assert shown.metadata_visible() and shown.state()["metadata"] is True
        shown.set_metadata_visible(False)
        assert not shown.metadata_visible() and not shown._info_button.isChecked()
        shown.apply_display_state({"metadata": True})
        assert shown.metadata_visible()
    finally:
        window.close()


@pytest.fixture(scope="module")
def fourd(tmp_path_factory: pytest.TempPathFactory):
    session, key = store_fourd(tmp_path_factory.mktemp("s"))
    return session, key


def test_the_gpu_and_task_segments_follow_the_compute_plane(qtbot, fourd, tmp_path: Path) -> None:
    from compute_helpers import wave_config

    session, key = fourd
    session.close()
    config = SiteConfig(
        name="t",
        backend=wave_config(),
        data=DataConfig(root=session.folder),
        compute=local_compute_config(tmp_path),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        assert window._gpu_segment.text() == "GPU: none held" and window._tasks_segment.text() == "↻ no tasks"
        manager = window._compute
        manager.request_lease(gpu_type="b200", hours=1)
        window._refresh_compute_segments()
        assert window._gpu_segment.text().startswith("GPU: B200 queued")
        deadline = time.time() + 30
        while time.time() < deadline and manager.lease().state != "active":
            manager.poll()
            qtbot.wait(100)
        window._refresh_compute_segments()
        assert window._gpu_segment.text().startswith("▮ GPU: B200 held · 0 h 5")
        record = manager.submit("ptyrad", {"key": key, "niter": 2})
        window._refresh_compute_segments()
        assert window._tasks_segment.text() == "↻ 1 running"
        deadline = time.time() + 60
        while time.time() < deadline and not manager.task(record.task_id).is_terminal:
            manager.poll()
            qtbot.wait(100)
        window._refresh_compute_segments()
        assert window._tasks_segment.text() == "↻ 1 done"
        # A click on either segment raises the Compute dock.
        window.fold_sidebar()
        window._gpu_segment.clicked.emit()
        assert window._sidebar.current() == "compute" and not window._sidebar_dock.isHidden()
        manager.release_lease()
    finally:
        window.close()
