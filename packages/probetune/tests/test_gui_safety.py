"""The window's half of what an independent review found could go wrong on a column."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from probetune.backends.column import ManualColumn
from probetune.driver import StopSignal
from probetune.gui.window import Approver, Connector
from probetune.profile import Profile
from probetune.record import read_events


@pytest.fixture
def make_window(open_window, tmp_path: Path):
    def make(speed: float = 3000.0, **kw: Any):
        profile = Profile.load("acem_spectra_ultra_300kv")
        return open_window(Connector(profile, state_dir=tmp_path, seed=11, speed=speed, **kw))

    return make


def _wait_done(qtbot, win, timeout: int = 40000) -> None:
    qtbot.waitUntil(lambda: not win.running and win.model.status != "running", timeout=timeout)


def test_a_second_click_does_not_answer_the_next_write(qtbot, make_window) -> None:
    win = make_window()
    win.writes_buttons["confirm"].setChecked(True)
    win.idle_box.setChecked(True)
    win.start_button.click()
    qtbot.waitUntil(lambda: win.writes_panel.send_button is not None, timeout=20000)
    send = win.writes_panel.send_button
    gateway = win.backends.corrector.gateway
    send.click()
    send.click()  # disabled by the first: a person's double click
    qtbot.waitUntil(lambda: gateway.writes >= 2, timeout=8000)  # WD goes in 2 pieces
    qtbot.wait(200)
    entries = win.backends.corrector.ledger.entries()
    assert [e["name"] for e in entries] == ["WD", "WD"], "A1 must wait for its own answer"
    win.stop_button.click()
    _wait_done(qtbot, win)
    win.close()


def test_a_stale_answer_cannot_answer_another_write() -> None:
    approver = Approver(StopSignal())
    approver.answer("S1", "WD", True)  # a late click on a write already answered

    class Asked:
        round, term = "S1", "A1"

    stop = approver.stop
    stop.request()
    assert approver(Asked()) is False, "A1 was never answered"


def test_the_window_starts_on_the_backend_asked_for(tmp_path: Path) -> None:
    profile = Profile.load("acem_spectra_ultra_300kv")
    asked_sim = Connector(profile, state_dir=tmp_path, host="10.0.0.1", initial="sim")
    assert asked_sim.kinds()[0][0] == "sim"
    asked_real = Connector(profile, state_dir=tmp_path, host="10.0.0.1", initial="ceos")
    assert asked_real.kinds()[0][0] == "ceos"
    assert asked_sim.paths_for("sim").ledger != asked_sim.paths_for("ceos").ledger
    assert dict(asked_real.kinds()) == {"ceos": "Column", "sim": "Simulator"}


def test_the_window_says_it_is_the_simulator(qtbot, make_window) -> None:
    win = make_window()
    assert "Simulator" in win.backend_chip.text()
    win.close()


def test_nothing_can_change_under_a_running_tune(qtbot, make_window) -> None:
    win = make_window(speed=200.0)
    win.idle_box.setChecked(True)
    win.start_button.click()
    qtbot.waitUntil(lambda: win.running, timeout=4000)
    for widget in (win.backend_seg, win.start_button, win.undo_button, win.rebase_button,
                   win.exposure_seg, win.idle_box, win.writes_buttons["auto"]):
        assert not widget.isEnabled(), widget
    assert win.stop_button.isEnabled()
    win.stop_button.click()
    _wait_done(qtbot, win)
    qtbot.waitUntil(lambda: win.start_button.isEnabled(), timeout=4000)
    win.close()


def test_the_operators_word_does_not_outlive_its_run(qtbot, make_window) -> None:
    win = make_window()
    win.idle_box.setChecked(True)
    win.start_button.click()
    _wait_done(qtbot, win)
    qtbot.waitUntil(lambda: win.start_button.isEnabled(), timeout=4000)
    assert not win.idle_box.isChecked()
    win.exposure_box.setChecked(True)
    win.mode_buttons["full"].click()  # changes the exposure the box vouched for
    assert not win.exposure_box.isChecked()
    win.close()


def test_closing_the_window_in_a_tableau_lets_the_record_end(qtbot, make_window) -> None:
    win = make_window(speed=150.0)
    win.idle_box.setChecked(True)
    win.start_button.click()
    qtbot.waitUntil(lambda: win.running, timeout=4000)
    qtbot.wait(100)
    win.close()
    assert win.isVisible(), "it waits for the running call"
    assert "Closing" in win.banner.text()
    qtbot.waitUntil(lambda: not win.isVisible(), timeout=20000)
    assert not win.running
    records = list(Path(win.paths.runs).rglob("*.jsonl"))
    assert read_events(records[0])[-1]["event"] == "end"
    assert win.backends.column.blanked


def test_a_watching_window_offers_no_send(open_window, tmp_path: Path) -> None:
    record = tmp_path / "run.jsonl"
    events = [
        {"event": "start", "t_min": 0.0, "config": {"mode": "quick"}, "profile": {}},
        {"event": "round", "t_min": 1.0, "round": "S1", "kind": "Standard", "d50_pm": 700.0,
         "state": {"A1": [1e-8, 0.0]}},
        {"event": "plan", "t_min": 1.0, "round": "S1", "writes": [
            {"term": "A1", "each": [1e-9, 0.0], "pieces": 1, "fraction": 0.5, "why": "the test"}]},
        {"event": "pending", "t_min": 1.0, "round": "S1", "term": "A1"},
    ]
    record.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    profile = Profile.load("acem_spectra_ultra_300kv")
    win = open_window(Connector(profile, state_dir=tmp_path), watch=record)
    assert win.model.pending() is not None
    assert win.writes_panel.send_button is None


def test_an_idle_stop_on_a_column_it_cannot_blank_says_so(qtbot, make_window) -> None:
    win = make_window()
    win.backends.column = ManualColumn()
    win.stop_button.click()
    qtbot.waitUntil(lambda: "by hand" in win.banner.text(), timeout=4000)
    win.close()


def test_esc_stops_from_anywhere(qtbot, make_window) -> None:
    from PySide6.QtCore import Qt

    win = make_window(speed=200.0)
    win.activateWindow()
    qtbot.waitUntil(win.isActiveWindow, timeout=4000)  # a key goes to the window in front
    win.idle_box.setChecked(True)
    win.start_button.click()
    qtbot.waitUntil(lambda: win.running, timeout=4000)
    qtbot.keyClick(win.table, Qt.Key.Key_Escape)  # wherever the focus happens to be
    _wait_done(qtbot, win)
    assert win.model.status == "stopped"


def test_the_beam_is_shown_open_only_while_it_is(qtbot, make_window) -> None:
    win = make_window(speed=150.0)
    win.idle_box.setChecked(True)
    win.start_button.click()
    qtbot.waitUntil(lambda: win.chips["blanker"].text() == "Beam open", timeout=8000)
    assert win.backends.column.blanked is False
    assert "tableau, beam open" in win.activity.text()
    win.stop_button.click()
    _wait_done(qtbot, win)
    qtbot.waitUntil(lambda: win.chips["blanker"].text() == "Beam blanked", timeout=8000)


def test_every_word_on_the_window_can_be_read() -> None:
    from probetune.gui.style import T, contrast

    for surface in (T.bg, T.surface, T.raised):
        for ink, need in ((T.text, 7.0), (T.text2, 4.5), (T.text3, 4.0), (T.accent, 4.5),
                          (T.good, 4.5), (T.warn, 4.5), (T.bad, 4.5)):
            assert contrast(ink, surface) >= need, (ink, surface)
    assert contrast(T.on_accent, T.accent) >= 4.5
    assert contrast(T.on_ink, T.ink) >= 7.0
    assert contrast("#FFFFFF", T.stop) >= 4.5
    assert contrast(T.on_viewport, T.viewport) >= 7.0
    assert contrast(T.on_viewport2, T.viewport) >= 4.5


def test_the_window_stays_light_on_a_dark_desktop(make_window) -> None:
    win = make_window()
    assert win.palette().window().color().lightness() > 200
    assert win.palette().base().color().lightness() > 240


def test_it_fits_a_small_screen_with_every_box_showing(open_window, tmp_path: Path) -> None:
    profile = Profile.load("acem_spectra_ultra_300kv")
    connector = Connector(profile, state_dir=tmp_path, host="127.0.0.1", port=9, initial="ceos")
    win = open_window(connector)
    assert win.by_hand_box.isVisibleTo(win) and win.exposure_box.isVisibleTo(win)
    win.say("A long message on the banner, as a run's end has.", "bad")
    minimum = win.centralWidget().minimumSizeHint()
    assert minimum.height() <= 790, "1080p at 125 %, less the title bar and the task bar"
    assert minimum.width() <= 1280


def test_a_report_is_offered_only_once_there_is_one(qtbot, make_window) -> None:
    win = make_window()
    assert not win.report_button.isEnabled()
    win.idle_box.setChecked(True)
    win.start_button.click()
    _wait_done(qtbot, win)
    assert win.report_button.isEnabled()
