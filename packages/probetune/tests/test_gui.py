"""The window, on the simulator, with no screen."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from probetune.cli import main
from probetune.gui.panels import MEAN_LABEL
from probetune.gui.window import Connector, TuneWindow
from probetune.profile import Profile

_FAST = 3000.0  # virtual seconds per real second: a tune takes well under a second of tableaux


@pytest.fixture
def window(open_window, tmp_path: Path) -> TuneWindow:
    profile = Profile.load("acem_spectra_ultra_300kv")
    return open_window(Connector(profile, state_dir=tmp_path, seed=11, speed=_FAST))


def _wait_done(qtbot, win: TuneWindow, timeout: int = 40000) -> None:
    qtbot.waitUntil(lambda: not win.running and win.model.status != "running", timeout=timeout)


def _start(win: TuneWindow) -> None:
    win.idle_box.setChecked(True)
    win.start_button.click()


def test_a_tune_runs_and_the_window_shows_it(qtbot, window: TuneWindow) -> None:
    _start(window)
    _wait_done(qtbot, window)
    assert window.model.status == "done"
    assert window.model.rounds[0].label == "S1"
    assert window.model.checks["n"] == 3
    # It ends on the checks' mean, which is what judges the probe.
    assert window._selected == MEAN_LABEL
    assert window.probe.caption == MEAN_LABEL
    assert window.hero.d50_text.endswith("pm")
    assert window.table.value_text("A1").endswith("nm")
    assert window.activity.text() == "Done"
    assert "writes this run" in window.summary.text()
    assert window.backends.column.blanked


def test_clicking_a_round_shows_its_reading_and_its_reasons(qtbot, window: TuneWindow) -> None:
    _start(window)
    _wait_done(qtbot, window)
    window.select_round("S1")
    assert window.probe.caption == "S1"
    assert window.writes_title.text().startswith("Planned writes")
    labels = window.writes_panel.findChildren(type(window.writes_title))
    texts = " ".join(label.text() for label in labels)
    assert "worth" in texts and "sent" in texts
    # S1's reading is out of target for A1, and the term below it is judged on its own limit.
    assert window.table.status_of("A1") == "out"
    assert window.table.status_of("S3") == "ok"


def test_a_tune_without_the_operators_word_is_refused_in_the_window(
    qtbot, window: TuneWindow
) -> None:
    window.start_button.click()
    qtbot.waitUntil(lambda: not window.running and window.banner.isVisible(), timeout=8000)
    assert "S-CORR GUI" in window.banner.text()
    assert window.backends.column.unblanks == 0
    assert window.start_button.isEnabled()


def test_confirm_each_waits_for_the_operator(qtbot, window: TuneWindow) -> None:
    window.writes_buttons["confirm"].setChecked(True)
    _start(window)
    qtbot.waitUntil(lambda: window.writes_panel.send_button is not None, timeout=20000)
    gateway = window.backends.corrector.gateway
    assert gateway.writes == 0  # nothing goes out on its own
    answered = 0
    while window.running and answered < 40:
        if window.writes_panel.send_button is not None:
            window.writes_panel.skip_button.click() if answered == 0 else (
                window.writes_panel.send_button.click()
            )
            answered += 1
        qtbot.wait(5)
    _wait_done(qtbot, window)
    assert answered >= 2
    first = window.model.rounds[0].writes
    assert first[0].status == "skipped"
    assert any(w.status == "sent" for w in first[1:])


def test_a_dry_run_sends_nothing(qtbot, window: TuneWindow) -> None:
    window.writes_buttons["dry"].setChecked(True)
    window.start_button.click()
    _wait_done(qtbot, window)
    assert window.model.status == "done"
    assert window.backends.corrector.gateway.writes == 0
    assert {w.status for w in window.model.rounds[0].writes} == {"dry"}


def test_stop_blanks_and_ends_the_run(qtbot, open_window, tmp_path: Path) -> None:
    profile = Profile.load("acem_spectra_ultra_300kv")
    win = open_window(Connector(profile, state_dir=tmp_path, seed=11, speed=200.0))
    _start(win)
    qtbot.waitUntil(lambda: win.running, timeout=4000)
    qtbot.wait(100)
    win.stop_button.click()
    _wait_done(qtbot, win, 20000)
    assert win.model.status == "stopped"
    assert win.backends.column.blanked
    assert win.backends.corrector.gateway.writes == 0
    qtbot.waitUntil(lambda: "Beam blanked" in win.banner.text(), timeout=4000)


def test_stop_with_nothing_running_blanks_the_beam(qtbot, window: TuneWindow) -> None:
    window.backends.column.blanked = False
    window.stop_button.click()
    qtbot.waitUntil(lambda: window.backends.column.blanked, timeout=4000)


def test_undo_and_a_simulated_reload(qtbot, window: TuneWindow) -> None:
    _start(window)
    _wait_done(qtbot, window)
    ledger = window.backends.corrector.ledger
    assert ledger.outstanding()
    before = len(ledger.entries())
    window.idle_box.setChecked(True)
    window.press_undo(False)
    qtbot.waitUntil(lambda: len(ledger.entries()) == before + 1, timeout=4000)
    window.press_rebase()
    qtbot.waitUntil(lambda: not window.model.meta, timeout=4000)
    assert ledger.outstanding() == {}
    assert window.rebase_button.text() == "Simulate a reload"
    # From the reload it tunes all over again.
    _start(window)
    _wait_done(qtbot, window)
    assert window.model.rounds[0].d50_pm > 300


def test_a_window_can_follow_a_run_an_agent_started(open_window, tmp_path: Path, capsys) -> None:
    code = main(
        ["tune", "--backend", "sim", "--fresh", "--gui-idle", "--state-dir", str(tmp_path), "--seed",
         "3", "--json"]
    )
    assert code == 0
    record = Path(json.loads(capsys.readouterr().out)["record"])
    profile = Profile.load("acem_spectra_ultra_300kv")
    stop_file = tmp_path / "STOP"
    win = open_window(Connector(profile, state_dir=tmp_path), watch=record, stop_file=stop_file)
    assert win.model.status == "done"
    assert win.backends is None  # it holds no connection at all
    assert not win.controls.isVisible()
    assert win.model.rounds and win.hero.d50_text.endswith("pm")
    win.stop_button.click()
    assert stop_file.exists()


def test_the_report_dialog_tells_the_run(qtbot, window: TuneWindow) -> None:
    _start(window)
    _wait_done(qtbot, window)
    window.report_button.click()
    assert window.report_dialog.isVisible()
    window.report_dialog.close()
