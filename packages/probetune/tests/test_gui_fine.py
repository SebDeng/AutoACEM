"""The window's Fine mode, on the simulator, with no screen."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QPlainTextEdit

from probetune.gui.window import Connector, TuneWindow
from probetune.profile import Profile
from probetune.record import read_events

_FAST = 3000.0


@pytest.fixture(scope="module")
def small() -> Profile:
    """Half the frame on half the field: the same pixel, in a quarter of the time."""
    shipped = Profile.load("acem_spectra_ultra_300kv")
    fine = shipped.fine
    return replace(
        shipped,
        fine=replace(
            fine,
            size_px=512,
            shape_field_m=fine.shape_field_m / 2,
            score_field_m=fine.score_field_m / 2,
        ),
    )


@pytest.fixture
def window(open_window, small: Profile, tmp_path: Path) -> TuneWindow:
    return open_window(Connector(small, state_dir=tmp_path, seed=11, speed=_FAST))


def _fine(win: TuneWindow) -> None:
    win.mode_buttons["fine"].click()


def _wait_done(qtbot, win: TuneWindow, timeout: int = 60000) -> None:
    # The start button comes back last, after the run's result has reached the banner.
    qtbot.waitUntil(
        lambda: not win.running and win.model.status != "running" and win.start_button.isEnabled(),
        timeout=timeout,
    )


def test_choosing_fine_leaves_only_what_it_needs(window: TuneWindow) -> None:
    assert window.page_stack.currentWidget() is not window.fine_page
    _fine(window)
    assert window.page_stack.currentWidget() is window.fine_page
    assert window.start_button.text() == "Start fine tune"
    assert window.fine_section.isVisible()
    assert window.idle_box.isVisible()
    for hidden in (
        window.tableau_section, window.writes_section, window.ledger_section, window.exposure_box,
    ):
        assert not hidden.isVisible()
    assert window.hero.lead.text() == "Column shape, m = 3"
    window.mode_buttons["quick"].click()
    assert window.page_stack.currentWidget() is not window.fine_page
    assert window.tableau_section.isVisible() and window.ledger_section.isVisible()
    assert not window.fine_section.isVisible()
    assert window.hero.lead.text() == "Probe D50"


def test_it_will_not_start_without_the_operators_word(qtbot, window: TuneWindow) -> None:
    _fine(window)
    window.start_button.click()
    qtbot.waitUntil(lambda: not window.running and window.banner.isVisible(), timeout=8000)
    assert "S-CORR" in window.banner.text()
    assert window.backends.column.frames == 0


def test_a_fine_tune_runs_and_shows_before_and_after(qtbot, window: TuneWindow) -> None:
    _fine(window)
    window.idle_box.setChecked(True)
    window.start_button.click()
    assert not window.mode_buttons["quick"].isEnabled()
    _wait_done(qtbot, window)
    assert window.model.status == "done", window.banner.text()
    assert window.banner.text().startswith("Done:")
    page = window.fine_page
    assert page.before.caption == "survey" and page.before._image is not None
    assert page.after.caption == "final" and page.after.title == "After"
    assert page.before._cell is not None and page.after._cell is not None
    assert "→" in window.hero.d50_text
    said = page.did.text()
    assert "A2 written" in said and "Stigmator moved" in said and "Objective moved" in said
    window.open_report()
    assert "survey" in window.report_dialog.findChild(QPlainTextEdit).toPlainText()
    window.report_dialog.close()


def test_a_stop_says_what_stands_and_what_to_do(qtbot, window: TuneWindow) -> None:
    _fine(window)
    window.idle_box.setChecked(True)
    window.start_button.click()
    qtbot.waitUntil(lambda: bool(window.model.kicks), timeout=30000)
    window.press_stop()
    _wait_done(qtbot, window)
    assert window.model.status == "stopped"
    text = window.banner.text()
    assert "A2 sent" in text and "Run it again" in text
    assert window.backends.column.blanked is True


def test_changing_kind_of_run_leaves_the_last_runs_page(qtbot, window: TuneWindow) -> None:
    _fine(window)
    window.idle_box.setChecked(True)
    window.start_button.click()
    qtbot.waitUntil(lambda: bool(window.model.looks), timeout=30000)
    window.press_stop()
    _wait_done(qtbot, window)
    assert window.page_stack.currentWidget() is window.fine_page
    window.mode_buttons["quick"].click()
    assert window.page_stack.currentWidget() is not window.fine_page
    assert not window.model.meta


def test_watching_a_fine_record_shows_its_page(
    qtbot, open_window, small: Profile, window: TuneWindow, tmp_path: Path
) -> None:
    _fine(window)
    window.idle_box.setChecked(True)
    window.start_button.click()
    _wait_done(qtbot, window)
    record = next(Path(tmp_path).rglob("fine_*.jsonl"))
    assert read_events(record)[-1]["status"] == "done"
    watcher = open_window(Connector(small), watch=record)
    assert watcher.page_stack.currentWidget() is watcher.fine_page
    assert watcher.fine_page.after.caption == "final"
    assert not watcher.controls.isVisible()


def test_a_frame_that_has_gone_says_so_and_does_not_end_the_window(
    qtbot, window: TuneWindow
) -> None:
    _fine(window)
    window.idle_box.setChecked(True)
    window.start_button.click()
    qtbot.waitUntil(lambda: bool(window.model.looks), timeout=30000)
    window.press_stop()
    _wait_done(qtbot, window)
    look = window.model.looks[0]
    view = window.fine_page.before
    view._path = None
    Path(look.image).unlink()
    window.refresh()
    assert view._image is None
    assert view.note == "No frame on this computer"
