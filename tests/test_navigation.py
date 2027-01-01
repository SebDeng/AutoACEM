"""Navigation prepares workflows without operating the column or losing drafts."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, Qt

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.qtui import navigation
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.navigation import CommandPalette, NavigationEntry, workflow_entries
from autoacem.qtui.panels.run_panel import RunPanel
from autoacem.recipes import RECIPES


@pytest.fixture(autouse=True)
def isolated_preferences(tmp_path: Path, monkeypatch):
    settings = QSettings(str(tmp_path / "navigation.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(navigation, "console_settings", lambda: settings)
    return settings


def visible_keys(browser: CommandPalette) -> list[str]:
    return [
        browser.results.item(i).data(Qt.ItemDataRole.UserRole).key
        for i in range(browser.results.count())
    ]


def test_search_matches_metadata_and_activation_only_prepares_the_form(qtbot) -> None:
    panel = RunPanel(RECIPES)
    qtbot.addWidget(panel)
    runs = []
    panel.run_requested.connect(lambda *args: runs.append(args))
    browser = CommandPalette(workflow_entries(RECIPES, panel.select_recipe), workflows_only=True)
    qtbot.addWidget(browser)
    browser.show()
    browser.search.setText("GRID atlas stem")
    assert "workflow:grid_atlas" in visible_keys(browser)
    qtbot.keyClick(browser.search, Qt.Key.Key_Return)
    assert panel.current_recipe == "grid_atlas"
    assert not runs
    assert not browser.isVisible()


def test_categories_filter_without_selecting_or_erasing_a_workflow(qtbot) -> None:
    panel = RunPanel(RECIPES)
    qtbot.addWidget(panel)
    panel.select_recipe("grid_atlas")
    panel.set_params({"rows": 9})
    browser = CommandPalette(workflow_entries(RECIPES, panel.select_recipe))
    qtbot.addWidget(browser)
    browser.show()
    tune = browser.categories.findItems("Tune", Qt.MatchFlag.MatchExactly)[0]
    browser.categories.setCurrentItem(tune)
    assert all(
        RECIPES[k.removeprefix("workflow:")].category == "tuning" for k in visible_keys(browser)
    )
    browser.search.setText("no such workflow")
    assert not visible_keys(browser)
    assert browser.empty.isVisible()
    assert not browser.open_button.isEnabled()
    qtbot.keyClick(browser.search, Qt.Key.Key_Escape)
    assert panel.current_recipe == "grid_atlas"
    assert panel.current_params()["rows"] == 9


def test_pins_survive_reopen_and_workflow_only_views_preserve_other_pins(qtbot) -> None:
    entries = workflow_entries(RECIPES, lambda _name: None)
    settings_entry = NavigationEntry("settings:test", "Test setting", "", "Settings", lambda: None)
    browser = CommandPalette([settings_entry, *entries])
    qtbot.addWidget(browser)
    browser.pin_button.click()
    browser.search.setText("grid atlas")
    browser.pin_button.click()
    workflow_browser = CommandPalette(entries, workflows_only=True)
    qtbot.addWidget(workflow_browser)
    workflow_browser.categories.setCurrentRow(1)  # pinned
    assert visible_keys(workflow_browser) == ["workflow:grid_atlas"]
    workflow_browser.pin_button.click()  # unpin without erasing the setting's pin
    reopened = CommandPalette([settings_entry, *entries])
    qtbot.addWidget(reopened)
    reopened.categories.setCurrentRow(1)
    assert visible_keys(reopened) == ["settings:test"]


def test_keyboard_navigation_and_live_availability(qtbot) -> None:
    activated = []
    available = [True]
    entries = [
        NavigationEntry(
            str(i),
            f"Command {i}",
            "",
            "Test",
            lambda i=i: activated.append(i),
            available=lambda: available[0],
        )
        for i in range(3)
    ]
    browser = CommandPalette(entries)
    qtbot.addWidget(browser)
    browser.show()
    qtbot.keyClick(browser.search, Qt.Key.Key_Down)
    assert browser.results.currentRow() == 1
    available[0] = False  # changed after the browser was opened
    qtbot.keyClick(browser.search, Qt.Key.Key_Return)
    assert not activated and browser.isVisible()
    assert not browser.open_button.isEnabled()
    available[0] = True
    qtbot.waitUntil(browser.open_button.isEnabled)
    qtbot.keyClick(browser.search, Qt.Key.Key_Up)
    qtbot.keyClick(browser.search, Qt.Key.Key_Return)
    assert activated == [0]


def test_switching_workflows_keeps_nested_drafts_and_retires_the_preview(qtbot) -> None:
    panel = RunPanel(RECIPES)
    qtbot.addWidget(panel)
    panel.select_recipe("survey_tune_atlas")
    panel.set_params({"focus": {"size_px": 128}, "atlas": {"rows": 7, "cols": 9}})
    expected = panel.current_params()
    panel.show_plan({"steps": [{"label": "old preview"}]})
    panel.select_recipe("single_haadf")
    panel.set_params({"size_px": 256})
    panel.select_recipe("survey_tune_atlas")
    assert panel.current_params() == expected
    assert panel._plan_box.isHidden()
    panel.select_recipe("single_haadf")
    assert panel.current_params()["size_px"] == 256


def test_run_lock_keeps_the_visible_form_bound_to_the_active_workflow(qtbot) -> None:
    panel = RunPanel(RECIPES)
    qtbot.addWidget(panel)
    panel.select_recipe("grid_atlas")
    panel.set_running(True)
    assert not panel.select_recipe("single_haadf")
    assert not panel._params_box.isEnabled()
    assert not panel._browse_button.isEnabled()
    assert panel._stop_button.isEnabled()
    panel.set_running(False)
    assert panel.select_recipe("single_haadf")
    assert panel._params_box.isEnabled()


def test_long_forms_scroll_while_execution_controls_stay_visible(qtbot) -> None:
    panel = RunPanel(RECIPES)
    qtbot.addWidget(panel)
    panel.resize(330, 560)
    panel.select_recipe("survey_tune_atlas")
    panel.show()
    qtbot.waitUntil(lambda: panel._details_scroll.verticalScrollBar().maximum() > 0)
    assert panel.rect().contains(panel._run_button.geometry().bottomRight())
    assert panel.rect().contains(panel._stop_button.geometry().bottomRight())
    assert panel.height() == 560


@pytest.fixture()
def console(qtbot, tmp_path):
    window = ConsoleWindow(
        SiteConfig(
            name="navigation-test",
            backend=TwinBackendConfig(seed=3, particle_count=30),
            data=DataConfig(root=tmp_path / "outputs"),
        )
    )
    qtbot.addWidget(window)
    yield window
    window.close()


def test_console_discovery_uses_its_registry_and_opens_a_hidden_inspector(qtbot, console) -> None:
    console.show()
    console.fold_sidebar()
    dock = console._sidebar_dock
    assert not dock.isVisible()
    console._open_navigation(workflows_only=True)
    browser = console._command_palette
    assert set(visible_keys(browser)) == {f"workflow:{name}" for name in console._registry}
    browser.search.setText("grid atlas")
    browser.activate_current()
    assert dock.isVisible() and console._sidebar.current() == "run"
    assert console._run_panel.current_recipe == "grid_atlas"
    assert console._active_run_id is None
    assert not list(console.session.folder.rglob("*.h5"))


def test_small_console_keeps_column_status_rows_readable(qtbot, console) -> None:
    console.resize(1280, 800)
    console.show()
    console._instrument_stack.set_expanded(True)  # the board is folded by default now
    qtbot.wait(20)
    for box in console._column_board._groups.values():
        if not box.isHidden():
            assert box.height() >= box.minimumSizeHint().height()


def test_palette_reuses_native_actions_and_retains_safe_navigation_during_runs(console) -> None:
    entries = console._navigation_entries()
    split = next(e for e in entries if e.title == "Split horizontally")
    invoked = []
    console._split_h_action.triggered.connect(lambda: invoked.append(True))
    split.activate()
    assert invoked == [True]
    console._active_run_id = "test-running"
    try:
        assert not next(e for e in entries if e.key.startswith("workflow:")).available()
        assert not next(e for e in entries if e.title == "Load sample").available()
        assert next(e for e in entries if e.title == "Search lab").available()
        assert next(e for e in entries if e.category == "Panels").available()
    finally:
        console._active_run_id = None


def test_corrupt_preferences_do_not_prevent_discovery(qtbot, isolated_preferences) -> None:
    isolated_preferences.setValue("navigation/pinned", '{"invalid": true}')
    browser = CommandPalette(workflow_entries(RECIPES, lambda _name: None))
    qtbot.addWidget(browser)
    assert browser.results.count() == len(RECIPES)
