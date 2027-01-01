"""Tools in the console: one entry for everything running, a pane beside the work (DESIGN §3.25).

The Tools icon opens a sidebar list of every running and available tool;
clicking one splits the work area with the tool's pane; a tool is owned by the console, so it outlives acquisitions,
workspace switches and a hidden pane — and nothing but Stop (or closing the
console) stops it.
"""

from __future__ import annotations

from pathlib import Path

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.instrument.types import ScanSettings
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.tool_views import DriftTrackerView, ToolsPanel
from autoacem.tools import DriftTracker, ToolState


def _window(qtbot, tmp_path: Path) -> ConsoleWindow:
    config = SiteConfig(
        name="t", backend=TwinBackendConfig(seed=7), data=DataConfig(root=tmp_path / "d")
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    window.resize(1400, 900)
    window.show()
    return window


def _live_frame(window: ConsoleWindow) -> None:
    """One live-view frame through the console's own live path."""
    frame = window._microscope.acquire_stem_frames(
        ScanSettings(size_px=64, dwell_time_s=2e-6), ["HAADF"]
    )[0]
    window._on_live_partial(
        frame.data,
        {
            "live_view": True,
            "fraction": 1.0,
            "time_s": frame.metadata.extra["twin_time_s"],
            "pixel_size_m": frame.metadata.pixel_size_m,
        },
    )


def test_a_tool_opens_as_a_pane_beside_the_workspace_and_survives_a_switch(
    qtbot, tmp_path: Path
) -> None:
    window = _window(qtbot, tmp_path)
    try:
        window.show_sidebar("tools")
        panel = window._sidebar.widget("tools")
        assert isinstance(panel, ToolsPanel) and panel.running_names() == []
        assert not window._tool_column.isVisible()
        panel.open_requested.emit("drift_tracker")  # a click on the tool's row
        pane = window._tool_column.pane("drift_tracker")
        assert pane is not None and window._tool_column.isVisible()
        assert isinstance(pane.view, DriftTrackerView)
        # Opening splits the work area; it does not start anything.
        left, right = window._work_split.sizes()
        assert left > 0 and right > 0
        assert window._work_split.widget(1) is window._tool_column
        assert window._tools.tool("drift_tracker").state is ToolState.IDLE
        # The pane is beside the workspace tabs, not in one: a new workspace
        # (another acquisition's tiles) leaves it where it is.
        window._workspace_tabs.add_workspace()
        window._workspace_tabs.set_current_index(1)
        assert window._tool_column.isVisible() and pane.isVisible()
    finally:
        window.close()


def test_started_it_is_listed_and_counted_fed_live_frames_and_outlives_its_pane(
    qtbot, tmp_path: Path
) -> None:
    window = _window(qtbot, tmp_path)
    tool = window._tools.tool("drift_tracker")
    assert isinstance(tool, DriftTracker)
    try:
        window.open_tool("drift_tracker")
        view = window._tool_column.pane("drift_tracker").view
        assert isinstance(view, DriftTrackerView)
        view.start_button.click()
        assert tool.running and view.start_button.text() == "Stop"
        assert not view.form.isEnabled()  # parameters apply at Start
        panel = window._sidebar.widget("tools")
        assert isinstance(panel, ToolsPanel) and panel.running_names() == ["drift_tracker"]
        assert window._tools_segment.isVisibleTo(window)
        assert window._tools_segment.text() == "1 tool: drift correction"

        # Frames are the tools' worker's, off the GUI thread: wait for them.
        _live_frame(window)
        qtbot.waitUntil(lambda: "reference taken" in tool.status, timeout=5000)
        assert tool.state is ToolState.RUNNING
        _live_frame(window)
        qtbot.waitUntil(lambda: tool.frames + tool.skipped == 1, timeout=5000)
        qtbot.waitUntil(lambda: view.lamp.text() == "● running", timeout=5000)
        qtbot.waitUntil(lambda: view._readouts["frames"].text().startswith("2 of 2"), timeout=5000)

        # ✕ hides the view; the tool is still running and still listed.
        window._tool_column.pane("drift_tracker").hide_requested.emit("drift_tracker")
        assert not window._tool_column.isVisible() and tool.running
        assert panel.running_names() == ["drift_tracker"]

        # Live view stopping (a workflow taking the scan generator) is a
        # pause, not a stop.
        window._on_live_view_requested(True)
        assert window._microscope.is_live_view_running()
        window._stop_live_view()
        assert tool.state is ToolState.WAITING and tool.running
        assert "feedback resumes with live view" in tool.status

        panel.stop_requested.emit("drift_tracker")  # Stop from the list
        assert tool.state is ToolState.IDLE and panel.running_names() == []
        assert not window._tools_segment.isVisibleTo(window)
        assert not window._microscope.get_piezo_state().jogging
    finally:
        window.close()


def test_closing_the_console_stops_every_tool(qtbot, tmp_path: Path) -> None:
    window = _window(qtbot, tmp_path)
    tool = window._tools.tool("drift_tracker")
    window._tools.start("drift_tracker")
    window._microscope.start_piezo_jog(1e-10, 0.0)  # as the tracker would
    stops: list[str] = []
    original = window._microscope.stop_piezo_jog

    def recording_stop() -> None:
        stops.append("stop")
        original()

    window._microscope.stop_piezo_jog = recording_stop  # type: ignore[method-assign]
    window.close()
    assert tool.state is ToolState.IDLE and stops == ["stop"]


def test_a_failed_tool_stays_in_the_list_and_turns_the_segment_red(
    qtbot, tmp_path: Path
) -> None:
    window = _window(qtbot, tmp_path)
    tool = window._tools.tool("drift_tracker")
    try:
        window._tools.start("drift_tracker")
        tool.state, tool.status = ToolState.ERROR, "the jog moved the field AWAY"
        window._tools.on_live_paused()  # any change notifies the listeners
        panel = window._sidebar.widget("tools")
        assert isinstance(panel, ToolsPanel) and panel.running_names() == ["drift_tracker"]
        assert window._tools_segment.text() == "drift correction failed"
        assert window._tools_segment.objectName() == "lampFault"
        window.apply_console_theme(True)  # the plots follow the theme without trouble
    finally:
        window.close()
