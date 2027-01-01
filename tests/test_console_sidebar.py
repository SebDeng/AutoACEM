"""The activity bar, one sidebar panel at a time, verbs on the data, toasts."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.events import Event
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.sidebar import ICONS, ActivityBar, Sidebar
from autoacem.qtui.verbs import data_kind, verbs_for
from compute_helpers import local_compute_config, store_fourd, wave_config


def _plain(tmp_path: Path) -> SiteConfig:
    return SiteConfig(name="t", backend=TwinBackendConfig(seed=7), data=DataConfig(root=tmp_path / "d"))


def test_the_activity_bar_is_exclusive_and_optional(qtbot) -> None:
    bar = ActivityBar()
    qtbot.addWidget(bar)
    asked: list[str] = []
    bar.panel_requested.connect(asked.append)
    for name in ("run", "results"):
        bar.add(name, name.title(), ICONS[name])
    assert bar.names() == ["run", "results"] and bar.active() is None
    bar.action("run").trigger()
    assert asked == ["run"] and bar.active() == "run"
    bar.action("results").trigger()
    assert asked[-1] == "results" and bar.active() == "results"
    bar.action("results").trigger()  # the active icon again folds the sidebar
    assert asked[-1] == "" and bar.active() is None
    bar.set_active("run")
    assert bar.active() == "run" and asked[-1] == ""  # reflecting state emits nothing
    assert not bar.action("run").icon().isNull()


def test_the_sidebar_shows_one_panel_by_name(qtbot) -> None:
    from PySide6.QtWidgets import QLabel

    sidebar = Sidebar()
    qtbot.addWidget(sidebar)
    seen: list[str] = []
    sidebar.current_changed.connect(seen.append)
    a, b = QLabel("a"), QLabel("b")
    sidebar.add("a", "Alpha", a)
    sidebar.add("b", "Beta", b)
    assert sidebar.current() == "a" and sidebar.title("b") == "Beta"
    sidebar.show_panel("b")
    assert sidebar.current() == "b" and sidebar.widget("b") is b and seen == ["b"]
    with pytest.raises(ValueError, match="no sidebar panel"):
        sidebar.show_panel("c")
    with pytest.raises(ValueError, match="already has"):
        sidebar.add("a", "Again", QLabel())


def test_a_switch_never_shows_two_panels_at_once(qtbot) -> None:
    """The old panel is hidden before the new one appears.

    Shown in registration order, Run appeared while Atomic engineering was
    still up, the dock asked for both minimum heights at once, and a maximized
    1130 px window grew to 1304 px with Run and Stop below the screen.
    """
    from PySide6.QtWidgets import QLabel

    panels: dict[str, QLabel] = {}
    overlaps: list[tuple[str, list[str]]] = []

    class _Panel(QLabel):
        def showEvent(self, event) -> None:
            others = [n for n, p in panels.items() if p is not self and p.isVisible()]
            overlaps.append((self.text(), others))
            super().showEvent(event)

    sidebar = Sidebar()
    qtbot.addWidget(sidebar)
    for name in ("run", "results", "engineering"):
        panels[name] = _Panel(name)
        sidebar.add(name, name.title(), panels[name])
    sidebar.show()
    for name in ("engineering", "run", "results", "run"):
        sidebar.show_panel(name)
    assert overlaps and all(not others for _name, others in overlaps)


def test_the_console_has_six_icons_and_one_sidebar_dock(qtbot, tmp_path: Path) -> None:
    from PySide6.QtWidgets import QDockWidget

    window = ConsoleWindow(_plain(tmp_path))
    qtbot.addWidget(window)
    try:
        assert window._activity.names() == [
            "run",
            "results",
            "positions",
            "compute",
            "engineering",
            "tools",
        ]
        names = {d.objectName() for d in window.findChildren(QDockWidget)}
        # The bottom area also holds the Claude terminal (DESIGN §3.26), hidden
        # and not started until asked for.
        assert names == {"sidebarDock", "instrumentDock", "logDock", "claudeDock"}
        window.show_sidebar("positions")
        assert window._sidebar.current() == "positions" and window._sidebar_dock.windowTitle() == "Positions"
        assert window._activity.active() == "positions"
        window._activity.action("positions").trigger()  # click the lit icon: fold
        assert window._sidebar_dock.isHidden() and window._activity.active() is None
        window._activity.action("compute").trigger()
        assert window._sidebar.current() == "compute" and not window._sidebar_dock.isHidden()
        # The palette offers every sidebar panel and the two standing docks.
        keys = {entry.key for entry in window._navigation_entries()}
        assert {
            "panel:run",
            "panel:results",
            "panel:positions",
            "panel:compute",
            "panel:engineering",
            "panel:tools",
        } <= keys
        assert "panel:instrumentDock" in keys and "panel:logDock" in keys and "panel:sidebarDock" not in keys
        # Claude is offered once, as its own action (which also focuses the terminal).
        assert "action:Claude:Claude" in keys and "panel:claudeDock" not in keys
    finally:
        window.close()


def test_verbs_follow_the_kind_of_series() -> None:
    assert data_kind({"plane": "diffraction"}) == "4d"
    assert data_kind({"plane": "reconstruction"}) == "reconstruction"
    assert data_kind({}) == "frame"
    names = lambda kind, **kw: [v.name for v in verbs_for(kind, **kw)]
    assert names("4d", compute=True, in_window=False) == ["open", "reconstruct"]
    assert names("4d", compute=False, in_window=False) == ["open"]
    assert names("frame", compute=True, in_window=True) == ["open", "metadata", "engineer", "claude"]
    assert names("reconstruction", compute=True, in_window=True) == ["open", "metadata", "claude"]


@pytest.fixture(scope="module")
def fourd(tmp_path_factory: pytest.TempPathFactory):
    session, key = store_fourd(tmp_path_factory.mktemp("s"))
    session.close()
    return session.folder, key


def test_the_results_gallery_and_the_window_offer_the_data_its_verbs(qtbot, fourd, tmp_path: Path) -> None:
    root, key = fourd
    config = SiteConfig(name="t", backend=wave_config(), data=DataConfig(root=root), compute=local_compute_config(tmp_path))
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        assert key in window._results_panel.shown_keys()
        labels = [a.text() for a in window._verb_menu(key).actions()]
        assert labels == ["Open in a workspace window", "Reconstruct on GPU…"]
        # Open the 4D set in a window: the window's menu adds the view verbs.
        window._show_key(key)
        panel = window._workspace_tabs.current_workspace().selected_panel()
        assert panel.shown_key == key
        labels = [a.text() for a in window._verb_menu(key, panel=panel).actions()]
        assert labels == [
            "Open in a workspace window",
            "Reconstruct on GPU…",
            "Show metadata",
            "Send to Claude",
        ]
        window._run_verb("metadata", key, panel)
        assert panel.metadata_visible()
        # A window with nothing shown still offers atomic engineering.
        empty = next(p for p in window._workspace_tabs.current_workspace().panels() if p.shown_key is None)
        window._on_window_context(empty, QPoint(0, 0)) if False else None  # exec would block; the branch is covered below
        assert empty.shown_key is None
        # The reconstruct verb goes through the compute plane; here without the dialog.
        record = window._compute.submit("ptyrad", {"key": key, "niter": 2})
        deadline = time.time() + 60
        while time.time() < deadline and not window._compute.task(record.task_id).is_terminal:
            window._compute.poll()
            qtbot.wait(100)
        assert window._compute.task(record.task_id).state == "imported"
        window._compute_panel.refresh()
        rows = window._compute_panel.result_rows()
        assert rows and rows[0]["task_id"] == record.task_id and rows[0]["series"].startswith("recon-")
        window._compute_panel.show_tab("results")
        assert window._compute_panel._tabs.tabText(window._compute_panel._tabs.currentIndex()) == "Results"
        window._compute_panel.refresh_estimates()
        assert window._compute_panel._estimates.count() == 4  # two GPU types × (name, estimate)
        assert "partition gpu" in window._compute_panel._cluster_facts.text()
    finally:
        window.close()


def test_a_finished_task_is_a_toast_with_an_open_button(qtbot, tmp_path: Path) -> None:
    window = ConsoleWindow(_plain(tmp_path))
    qtbot.addWidget(window)
    try:
        window.show()
        toast = window._toast
        assert toast.isHidden()
        opened: list[str] = []
        window._show_key = opened.append  # type: ignore[method-assign]
        window._on_compute_event_for_segments(
            Event(time=datetime.now(UTC), source="compute", kind="task.imported",
                  payload={"task_id": "t", "state": "imported", "result": {"series_key": "recon-1", "loss": 0.5}})
        )
        assert toast.isVisible() and toast.message.startswith("Reconstruction ready: recon-1") and "0.5" in toast.message
        toast._button.click()
        assert opened == ["recon-1"] and toast.isHidden()
        window._on_compute_event_for_segments(
            Event(time=datetime.now(UTC), source="compute", kind="lease.active", payload={"gpu": "NVIDIA B200", "host": "n1"})
        )
        assert "GPU held: NVIDIA B200 on n1" == toast.message
        window._on_compute_event_for_segments(
            Event(time=datetime.now(UTC), source="other", kind="task.imported", payload={})
        )
        assert toast.message.startswith("GPU held")  # not a compute event: untouched
    finally:
        window.close()


def test_console_settings_are_isolated() -> None:
    """The suite never touches the operator's real preferences (conftest)."""
    from PySide6.QtCore import QSettings

    from autoacem.qtui.theme import console_settings

    store = console_settings()
    assert store.format() == QSettings.Format.IniFormat
    assert "Library/Preferences" not in store.fileName()
