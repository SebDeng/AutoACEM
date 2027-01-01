"""The window: start a tune, watch it, stop it, confirm its writes, take them back.

It runs the same ``session.run_tune`` and ``session.run_fine`` as the command line, on a thread, and
shows what the run's events say. With ``watch`` it only follows a record that another process is writing, so a person can
see a run an agent started, and it sends nothing (its Stop creates the stop file, if it was given
one).
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFont, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..clock import now
from ..driver import StopSignal
from ..engine import TuneConfig, Write
from ..errors import ProbetuneError
from ..offsets import OffsetBook
from ..profile import Profile
from ..record import LookView, RoundView, RunModel, Tail, WriteView
from ..report import run_report
from ..session import (
    Backends,
    Paths,
    WriterBusy,
    WriterLock,
    open_ceos,
    open_sim,
    preflight,
    rebase,
    run_checks,
    run_fine,
    run_tune,
    undo,
)
from ..terms import show_value
from .controls import (
    Mark,
    ModeCard,
    Pill,
    Segmented,
    StatusDot,
    WordBox,
    app_icon,
    hairline,
    muted,
    section,
)
from .panels import (
    MEAN_LABEL,
    D50Plot,
    FinePage,
    Hero,
    ProbeView,
    TermGauges,
    WritesPanel,
    kind_text,
)
from .style import T, light_palette, mono_font, nice, stylesheet, ui_font

#: Every thread still running. Python must not collect one while it runs, whatever has become of the
#: window that started it: Qt aborts the whole process if a running QThread is destroyed.
_RUNNING: set[QThread] = set()


class Task(QThread):
    """One call off the window's thread; says how it went."""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self._fn = fn
        # Pruned here, on the window's thread: a thread must not drop the last reference to itself.
        _RUNNING.difference_update({t for t in _RUNNING if t.isFinished()})
        _RUNNING.add(self)

    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:  # noqa: BLE001 - shown on the banner, whatever it was
            text = str(exc) if isinstance(exc, ProbetuneError) else f"{type(exc).__name__}: {exc}"
            self.failed.emit(text)
        else:
            self.done.emit(result)


class RunThread(Task):
    """A run. Its events cross to the window's thread as they happen."""

    event = Signal(object)

    def __init__(self, fn: Callable[[Callable[[dict], None]], Any]) -> None:
        super().__init__(lambda: fn(self.event.emit))


class Approver:
    """Waits for the operator's answer to one named write, or the stop.

    An answer is for a write by name (its round and term), so a late or a repeated click cannot
    answer the next one. Neither repeats within a run.
    """

    def __init__(self, stop: StopSignal) -> None:
        self.stop = stop
        self._answers: dict[tuple[str, str], bool] = {}
        self._changed = threading.Condition()

    def __call__(self, write: Write) -> bool:
        key = (write.round, write.term)
        with self._changed:
            while key not in self._answers:
                if self.stop.engaged():
                    return False
                self._changed.wait(0.05)
            return self._answers.pop(key)

    def answer(self, round_label: str, term: str, yes: bool) -> None:
        with self._changed:
            self._answers[(round_label, term)] = yes
            self._changed.notify_all()


@dataclass
class Connector:
    """What the window can connect to, and where each one's files live."""

    profile: Profile
    state_dir: Path | None = None
    ledger: Path | None = None
    host: str | None = None
    port: int = 7072
    autoscript_host: str | None = None
    autoscript_port: int = 7521
    scenario: str = "sim_acem_reload"
    seed: int | None = None
    speed: float | None = 60.0
    stop_file: Path | None = None
    #: The backend asked for, shown first and connected to first.
    initial: str = "sim"

    def kinds(self) -> list[tuple[str, str]]:
        out = [("sim", "Simulator")]
        if self.host:
            out.append(("ceos", "Column"))
        return sorted(out, key=lambda kind: kind[0] != self.initial)

    def paths_for(self, kind: str) -> Paths:
        if self.state_dir is not None:
            base = Paths.under(self.state_dir, ledger=self.ledger)
            return base.for_sim() if kind == "sim" else base
        if kind == "sim":
            return Paths.default_sim()
        assert self.host is not None
        return Paths.default_ceos(self.host, self.port, ledger=self.ledger)

    def open(self, kind: str) -> tuple[Backends, Paths]:
        paths = self.paths_for(kind)
        if kind == "sim":
            backends = open_sim(
                self.profile, paths, scenario=self.scenario, seed=self.seed, speed=self.speed,
                stop_file=self.stop_file,
            )
            backends.set_exposure = lambda seconds: None
            return backends, paths
        assert self.host is not None
        backends = open_ceos(
            self.profile, paths, self.host, self.port, autoscript_host=self.autoscript_host,
            autoscript_port=self.autoscript_port, stop_file=self.stop_file,
        )
        return backends, paths


def _card(title: QWidget | None, body: QWidget, right: QWidget | None = None) -> QFrame:
    frame = QFrame()
    frame.setObjectName("card")
    column = QVBoxLayout(frame)
    column.setContentsMargins(16, 12, 16, 14)
    column.setSpacing(10)
    if title is not None or right is not None:
        head = QHBoxLayout()
        head.setSpacing(8)
        if title is not None:
            head.addWidget(title)
        head.addStretch(1)
        if right is not None:
            head.addWidget(right)
        column.addLayout(head)
    column.addWidget(body, 1)
    return frame


_TONES = {
    "good": (T.good, T.good_soft),
    "warn": (T.warn, T.warn_soft),
    "bad": (T.bad, T.bad_soft),
    None: (T.text2, T.raised),
}
_WRITES_HINT = {
    "auto": "Every planned write goes out.",
    "confirm": "You send or skip each one.",
    "dry": "Measures and plans. Sends nothing.",
}
_OFFSET_HINT = {
    "stored": "Only straight after a reload.",
    "measure": "One more Fast tableau, after any excursion.",
}


class TuneWindow(QMainWindow):
    """One window on one column."""

    def __init__(
        self,
        connector: Connector,
        *,
        watch: Path | None = None,
        stop_file: Path | None = None,
        stale_s: float = 60.0,
    ) -> None:
        super().__init__()
        self.connector = connector
        self.profile = connector.profile
        self.watch = watch
        self.stop_file = stop_file
        self.model = RunModel()
        self.backends: Backends | None = None
        self.paths: Paths | None = None
        self.stop_signal: StopSignal | None = None
        self.approver: Approver | None = None
        self.thread_: RunThread | None = None
        self._tasks: list[QThread] = []
        self._selected: str | None = None
        self._follow = True
        self._last_record: str | None = None
        self._status_read_at: float | None = None
        self._closing = False
        self._undo_stop: StopSignal | None = None
        self.setWindowTitle(self._title())
        self.setWindowIcon(app_icon())
        self.setPalette(light_palette())
        self.setStyleSheet(stylesheet())
        self._build()
        self._size_to_screen()
        if watch is None:
            self._connect(connector.kinds()[0][0])
            # A repaint, which costs no round trip. The status is read when connecting, after a
            # run and on request, and never on a timer: the AutoScript client is one socket with no
            # timeout, and polling it would wait behind a run's own calls. An old reading goes dim,
            # and never stays green.
            self._stale_s = stale_s
            self._stale_timer = QTimer(self)
            self._stale_timer.timeout.connect(self._dim_if_stale)
            self._stale_timer.start(2000)
            self.refresh_status()
        else:
            self._tail = Tail(watch)
            self._tail_timer = QTimer(self)
            self._tail_timer.timeout.connect(self.poll_watch)
            self._tail_timer.start(500)
            self.poll_watch()
        self.refresh()

    def _title(self) -> str:
        name = self.profile.name
        return f"probetune: watching {self.watch.name}" if self.watch else f"probetune: {name}"

    # -- building -------------------------------------------------------------------------

    def _size_to_screen(self) -> None:
        """The size it was designed at, or what the screen has: a microscope PC often runs at 125 %."""
        screen = self.screen().availableGeometry()
        self.resize(min(1320, screen.width()), min(880, screen.height()))

    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        root.setFont(ui_font(13))
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_header())
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.controls = self._build_sidebar()
        self.controls.setVisible(self.watch is None)
        body.addWidget(self.controls)
        body.addLayout(self._build_main(), 1)
        outer.addLayout(body, 1)
        self.setCentralWidget(root)
        stop_key = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        stop_key.activated.connect(self.stop_button.click)

    def _build_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(60)
        row = QHBoxLayout(header)
        row.setContentsMargins(18, 0, 16, 0)
        row.setSpacing(10)
        row.addWidget(Mark())
        name = QLabel("probetune")
        name.setFont(ui_font(15, QFont.Weight.DemiBold))
        row.addWidget(name)
        row.addSpacing(6)
        self.backend_chip = Pill("Not connected")
        self.backend_chip.setFont(ui_font(12))
        if self.watch is not None:
            self.backend_chip.show_simulator(f"Watching {self.watch.name} \u00b7 sends nothing")
        else:
            self.backend_chip.show_simulator("Not connected")
        row.addWidget(self.backend_chip)
        row.addStretch(1)
        self.chips = {
            name: StatusDot(text)
            for name, text in (
                ("gateway", "Gateway"),
                ("STEM", "STEM"),
                ("field", "Field"),
                ("blanker", "Beam"),
                ("writes", "Policy"),
                ("writer", "Writer"),
            )
        }
        for key, chip in self.chips.items():
            chip.setVisible(self.watch is None or key == "blanker")
            row.addWidget(chip)
        row.addSpacing(4)
        self.status_age = muted("", 11)
        self.status_age.setWordWrap(False)
        self.status_age.setStyleSheet(f"color: {T.text3};")
        self.status_age.setVisible(self.watch is None)
        row.addWidget(self.status_age)
        self.read_button = QPushButton("Read")
        self.read_button.setObjectName("quiet")
        self.read_button.setFont(ui_font(12))
        self.read_button.setToolTip("Asks the gateway and the microscope what is true now")
        self.read_button.clicked.connect(self.refresh_status)
        self.read_button.setVisible(self.watch is None)
        row.addWidget(self.read_button)
        row.addSpacing(10)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("stop")
        self.stop_button.setFont(ui_font(14, QFont.Weight.DemiBold))
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.setToolTip(
            "Esc. Blanks the beam at once and sends nothing more. A running tableau cannot be "
            "cancelled, so it ends on the blanked beam."
        )
        self.stop_button.clicked.connect(self.press_stop)
        if self.watch is not None and self.stop_file is None:
            self.stop_button.setEnabled(False)
            self.stop_button.setToolTip("Watching only: open with --stop-file to be able to stop it")
        row.addWidget(self.stop_button)
        return header

    def _build_sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("sidebar")
        column = QVBoxLayout(side)
        column.setContentsMargins(16, 16, 16, 14)
        column.setSpacing(16)

        kinds = self.connector.kinds()
        self.backend_seg = Segmented(kinds, kinds[0][0])
        self.backend_seg.changed.connect(self._connect)
        backend = section("Backend", self.backend_seg)
        backend.setVisible(len(kinds) > 1)
        column.addWidget(backend)

        self.mode_buttons = {
            "quick": ModeCard("Quick", "about 5 min"),
            "full": ModeCard("Full", "about 15 min"),
            "check": ModeCard("Check", "3 readings"),
            "fine": ModeCard("Fine", "on the crystal"),
        }
        group = QButtonGroup(side)
        group.setExclusive(True)
        for key, card in self.mode_buttons.items():
            group.addButton(card)
            card.clicked.connect(lambda _=False, k=key: self._mode_changed(k))
        self.mode_buttons["quick"].setChecked(True)
        column.addWidget(section("Run", *self.mode_buttons.values()))

        self.writes_seg = Segmented(
            [("auto", "Auto"), ("confirm", "Confirm each"), ("dry", "Dry run")], "auto"
        )
        self.writes_buttons = self.writes_seg.buttons
        self.writes_hint = muted(_WRITES_HINT["auto"], 11)
        for key, button in self.writes_buttons.items():
            button.toggled.connect(
                lambda on, k=key: self.writes_hint.setText(_WRITES_HINT[k]) if on else None
            )
        self.writes_section = section("Writes", self.writes_seg, self.writes_hint)
        column.addWidget(self.writes_section)

        self.exposure_seg = Segmented([("0.5", "0.5 s"), ("0.7", "0.7 s")], "0.5")
        self.exposure_seg.changed.connect(lambda _key: self.exposure_box.setChecked(False))
        self.offset_seg = Segmented([("stored", "Stored"), ("measure", "Measure")], "stored")
        self.offset_seg.setToolTip(
            "A stored offset assumes this state came from a reload. After anything else, measure "
            "it: a stale offset makes the tune chase a false reading while it reports convergence."
        )
        self.offset_hint = muted(_OFFSET_HINT["stored"], 11)
        self.offset_seg.changed.connect(lambda key: self.offset_hint.setText(_OFFSET_HINT[key]))
        tableau = QWidget()
        grid = QGridLayout(tableau)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        grid.addWidget(muted("Exposure"), 0, 0)
        grid.addWidget(self.exposure_seg, 0, 1)
        grid.addWidget(muted("Fast offset"), 1, 0)
        grid.addWidget(self.offset_seg, 1, 1)
        grid.addWidget(self.offset_hint, 2, 0, 1, 2)
        self.tableau_section = section("Tableau", tableau)
        column.addWidget(self.tableau_section)

        self.fine_section = section(
            "On the crystal",
            muted(
                "Put a fresh area under the beam, in zone and near focus. It tunes A2, A1 and C1 from "
                "the image. If it goes wrong, run it again, or reload.",
                12,
            ),
        )
        self.fine_section.setVisible(False)
        column.addWidget(self.fine_section)

        self.idle_box = WordBox("S-CORR GUI idle", "Nothing else is driving the corrector")
        self.exposure_box = WordBox("Exposure set", "In the S-CORR GUI: the gateway cannot")
        self.by_hand_box = WordBox("Beam and field by hand", "No link to the microscope")
        self.by_hand_box.setVisible(False)
        column.addWidget(section("Your word", self.idle_box, self.exposure_box, self.by_hand_box))

        self.start_button = QPushButton("Start quick tune")
        self.start_button.setObjectName("primary")
        self.start_button.setFont(ui_font(14, QFont.Weight.DemiBold))
        self.start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_button.clicked.connect(self.start_run)
        column.addWidget(self.start_button)

        column.addStretch(1)
        self.ledger_line = hairline()
        column.addWidget(self.ledger_line)
        self.summary = muted("", 12)
        self.undo_button = QPushButton("Undo last")
        self.undo_all_button = QPushButton("Undo all")
        self.rebase_button = QPushButton("Rebase after a reload...")
        for button in (self.undo_button, self.undo_all_button, self.rebase_button):
            button.setFont(ui_font(12))
        self.undo_button.clicked.connect(lambda: self.press_undo(False))
        self.undo_all_button.clicked.connect(self._confirm_undo_all)
        self.rebase_button.clicked.connect(self._confirm_rebase)
        pair = QHBoxLayout()
        pair.setSpacing(6)
        pair.addWidget(self.undo_button)
        pair.addWidget(self.undo_all_button)
        ledger = section("Ledger", self.summary)
        self.ledger_section = ledger
        ledger.layout().addLayout(pair)
        ledger.layout().addWidget(self.rebase_button)
        column.addWidget(ledger)
        # It scrolls rather than set the window's height: a small screen must still show the probe.
        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(284)
        return scroll

    def _build_main(self) -> QVBoxLayout:
        main = QVBoxLayout()
        main.setContentsMargins(14, 14, 14, 14)
        main.setSpacing(12)
        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        self.banner.setFont(ui_font(13))
        main.addWidget(self.banner)

        self.activity = StatusDot("Ready", keep_whole=True)
        self.report_button = QPushButton("Report")
        self.report_button.setFont(ui_font(12))
        self.report_button.clicked.connect(self.open_report)
        right = QWidget()
        stack = QVBoxLayout(right)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(8)
        stack.addWidget(self.activity, 0, Qt.AlignmentFlag.AlignRight)
        stack.addWidget(self.report_button, 0, Qt.AlignmentFlag.AlignRight)
        self.hero = Hero(right)
        main.addWidget(self.hero)

        self.plot = D50Plot()
        self.plot.selected.connect(self.select_round)
        self.probe = ProbeView(self.profile.probe)
        self.table = TermGauges()
        self.table_title = QLabel("Reading")
        self.table_title.setFont(ui_font(13, QFont.Weight.Medium))
        self.writes_panel = WritesPanel(self.answer_write)
        self.writes_title = QLabel("Writes")
        self.writes_title.setFont(ui_font(13, QFont.Weight.Medium))
        self.plot_title = muted("D50 in pm against minutes, log scale", 12)
        self.plot_title.setWordWrap(False)
        self.plot_hint = muted("Click a round", 11)
        self.plot_hint.setWordWrap(False)
        self.plot_hint.setStyleSheet(f"color: {T.text3};")

        tune_page = QWidget()
        grid = QGridLayout(tune_page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(12)
        grid.addWidget(_card(self.plot_title, self.plot, self.plot_hint), 0, 0)
        grid.addWidget(self.probe, 0, 1)
        grid.addWidget(_card(self.table_title, self.table), 1, 0)
        grid.addWidget(_card(self.writes_title, self.writes_panel), 1, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 0)
        self.fine_page = FinePage()
        self.page_stack = QStackedWidget()
        self.page_stack.addWidget(tune_page)
        self.page_stack.addWidget(self.fine_page)
        main.addWidget(self.page_stack, 1)
        return main

    # -- connecting and the status --------------------------------------------------------

    def _connect(self, kind: str) -> None:
        if self.running:
            return
        try:
            self.backends, self.paths = self.connector.open(kind)
        except Exception as exc:  # noqa: BLE001 - shown on the banner, whatever it was
            self.say(f"Could not connect: {type(exc).__name__}: {exc}", "bad")
            self.backends = None
            return
        is_sim = kind == "sim"
        # What the operator gave their word about was the last backend.
        self.idle_box.setChecked(False)
        self.exposure_box.setChecked(False)
        self.by_hand_box.setChecked(False)
        fine = self._mode() == "fine"
        self.exposure_box.setVisible(self.backends.set_exposure is None and not fine)
        self.by_hand_box.setVisible(getattr(self.backends.column, "by_hand", False) and not fine)
        self.rebase_button.setText("Simulate a reload" if is_sim else "Rebase after a reload...")
        if is_sim:
            self.backend_chip.show_simulator("Simulator \u00b7 moves nothing")
        else:
            self.backend_chip.show_live(f"Live column \u00b7 {self.backends.label}")
        self._status_read_at = None
        for chip in self.chips.values():
            chip.dim()
        self.say("")
        self.refresh_status()

    def _run_task(
        self,
        fn: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[str], None] | None = None,
    ) -> Task:
        task = Task(fn)
        task.done.connect(done)
        task.failed.connect(failed or (lambda text: self.say(text, "bad")))
        task.finished.connect(self._task_finished)
        self._tasks.append(task)
        task.start()
        return task

    def _task_finished(self) -> None:
        # A bound method, so that Qt drops the connection if the window has gone.
        task = self.sender()
        task.wait(2000)
        self._tasks.remove(task)
        self._close_if_waiting()

    def refresh_status(self) -> None:
        """Read what is true, off the window's thread. Not during a run: the run is the writer."""
        if self.running or self.backends is None or self.paths is None:
            return
        backends, paths, profile = self.backends, self.paths, self.profile

        def read() -> dict[str, Any]:
            checks = preflight(backends, profile)
            try:
                with WriterLock(paths.lock):
                    busy = False
            except WriterBusy:
                busy = True
            return {"checks": checks, "writer_busy": busy}

        self._run_task(read, self._show_status, lambda _text: None)

    def _show_status(self, status: dict[str, Any]) -> None:
        labels = {
            "gateway": ("Gateway", "No gateway"),
            "STEM": ("STEM", "Not STEM"),
            "field": ("Field", "Wrong field"),
        }
        for check in status["checks"]:
            if check.name in labels:
                text = labels[check.name][0 if check.ok else 1]
                self.chips[check.name].show_state(check.ok, text, check.detail)
            elif check.name == "blanker":
                text = {"closed": "Beam blanked", "open": "Beam open"}.get(
                    check.detail, "Beam: by hand"
                )
                if check.ok and check.detail == "open":
                    self.chips["blanker"].show_warning(text, check.detail)
                else:
                    self.chips["blanker"].show_state(check.ok, text, check.detail)
            elif check.name == "writes":
                measure_on = next(c for c in status["checks"] if c.name == "measure").ok
                ok = check.ok and measure_on
                self.chips["writes"].show_state(
                    ok, "Policy on" if ok else "Policy off", check.detail
                )
        if self._mode() == "fine":
            self.chips["field"].show_state(None, "Field: set by the run")
        self._status_read_at = time.monotonic()
        self.status_age.setText(now().strftime("%H:%M:%S"))
        busy = status["writer_busy"]
        self.chips["writer"].show_state(
            not busy, "Writer busy" if busy else "Writer free",
            "Another probetune process holds the corrector" if busy else "",
        )
        ledger = self.backends.corrector.ledger if self.backends else None
        if ledger is not None and not self.model.meta:
            n = len(ledger.outstanding())
            words = "1 term" if n == 1 else f"{n} terms"
            self.summary.setText(f"{words} outstanding in the ledger" if n else "Ledger clear")

    def _dim_if_stale(self) -> None:
        at = self._status_read_at
        if at is not None and time.monotonic() - at > self._stale_s:
            self._status_read_at = None
            for chip in self.chips.values():
                chip.dim()

    # -- a run ----------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.thread_ is not None and self.thread_.isRunning()

    def _mode(self) -> str:
        return next(k for k, b in self.mode_buttons.items() if b.isChecked())

    def _writes(self) -> str:
        return self.writes_seg.value()

    def _start_text(self) -> str:
        return {
            "quick": "Start quick tune", "full": "Start full tune", "check": "Start 3 checks",
            "fine": "Start fine tune",
        }[self._mode()]

    def _mode_changed(self, mode: str) -> None:
        self.start_button.setText(self._start_text())
        fine = mode == "fine"
        self.tableau_section.setVisible(not fine)
        self.fine_section.setVisible(fine)
        self.writes_section.setVisible(not fine)
        self.ledger_section.setVisible(not fine)
        self.ledger_line.setVisible(not fine)
        # The last run's page stays only while the choice is of the same kind as that run.
        if not self.running and self.model.meta and self.model.is_fine != fine:
            self.model = RunModel()
            self._selected, self._follow = None, True
        self.exposure_box.setVisible(
            not fine and self.backends is not None and self.backends.set_exposure is None
        )
        self.by_hand_box.setVisible(
            not fine
            and self.backends is not None
            and getattr(self.backends.column, "by_hand", False)
        )
        self.refresh()
        self.refresh_status()
        if fine:
            return
        exposure = "0.7" if mode == "full" else "0.5"
        if exposure != self.exposure_seg.value():
            self.exposure_seg.set_value(exposure)
            self.exposure_box.setChecked(False)  # the word was for the other exposure

    def _config(self, mode: str) -> TuneConfig:
        exposure = float(self.exposure_seg.value())
        measure = self.offset_seg.value() == "measure"
        if mode == "full":
            return TuneConfig.full(exposure_s=exposure)
        return TuneConfig.quick(exposure_s=exposure, measure_offset=measure)

    def start_run(self) -> None:
        if self.running or self.backends is None or self.paths is None:
            return
        mode = self._mode()
        writes = self._writes()
        backends, paths, profile = self.backends, self.paths, self.profile
        exposure = float(self.exposure_seg.value())
        gateway = getattr(backends.corrector, "gateway", None)
        if gateway is not None:
            gateway.exposure_s = exposure
            gateway.seed_offsets(OffsetBook(paths.offsets), exposure)
        stop = StopSignal(self.stop_file)
        self.stop_signal = stop
        self.approver = Approver(stop) if writes == "confirm" and mode != "fine" else None
        idle, confirmed = self.idle_box.isChecked(), self.exposure_box.isChecked()
        by_hand = self.by_hand_box.isChecked()
        self.model = RunModel()
        self._selected, self._follow = None, True
        self.say("")

        if mode == "fine":
            def job(sink: Callable[[dict], None]) -> Any:
                if gateway is not None:
                    gateway.start_crystal()
                return run_fine(
                    backends, profile, paths, gui_idle=idle, sinks=[sink], stop=stop
                )
        elif mode == "check":
            def job(sink: Callable[[dict], None]) -> Any:
                return run_checks(
                    backends, profile, paths, 3, exposure_s=exposure, by_hand=by_hand, sinks=[sink],
                    stop=stop,
                )
        else:
            cfg = self._config(mode)
            self.plot.set_goal(cfg.goal_pm)
            approver = self.approver

            def job(sink: Callable[[dict], None]) -> Any:
                return run_tune(
                    backends, profile, paths, cfg, writes=writes, gui_idle=idle,
                    exposure_confirmed=confirmed, by_hand=by_hand, approve=approver, sinks=[sink],
                    stop=stop,
                )

        thread = RunThread(job)
        thread.event.connect(self.on_event)
        thread.done.connect(self._run_done)
        thread.failed.connect(self._run_refused)
        thread.finished.connect(self._run_finished)
        self.thread_ = thread
        self._set_busy(True)
        self.start_button.setText("Running\u2026")
        self.chips["writer"].show_state(True, "Writer: this window")
        thread.start()
        self.refresh()

    def on_event(self, event: dict[str, Any]) -> None:
        self.model.feed(event)
        kind = event.get("event")
        by_hand = self.backends is not None and getattr(self.backends.column, "by_hand", False)
        if not by_hand:
            if kind == "tableau":
                self.chips["blanker"].show_warning("Beam open", f"{event.get('kind')} tableau")
            elif kind == "measure":
                self.chips["blanker"].show_state(True, "Beam blanked")
        pending = self.model.pending()
        if pending is not None:
            self._selected, self._follow = pending.round, False
        elif event.get("event") == "checks":
            self._selected, self._follow = MEAN_LABEL, False
        elif self._follow and self.model.rounds:
            self._selected = self.model.rounds[-1].label
        elif event.get("event") == "write" and self.approver is not None:
            self._follow = True
        self.refresh()

    def _set_busy(self, busy: bool) -> None:
        """While something holds the corrector, what would change it under the run is locked."""
        for widget in (
            *self.mode_buttons.values(),
            *self.writes_buttons.values(),
            self.backend_seg,
            self.exposure_seg,
            self.offset_seg,
            self.exposure_box,
            self.by_hand_box,
            self.idle_box,
            self.start_button,
            self.read_button,
            self.undo_button,
            self.undo_all_button,
            self.rebase_button,
        ):
            widget.setEnabled(not busy)

    def _beam_words(self) -> str:
        by_hand = self.backends is not None and getattr(self.backends.column, "by_hand", False)
        return "Close the beam by hand." if by_hand else "Beam blanked."

    def _run_done(self, result: dict[str, Any]) -> None:
        self._last_record = result.get("record")
        status, reason = result["status"], result.get("reason", "")
        if status == "done":
            checks = result.get("checks") or {}
            judged = f" Checks' mean state: {checks['mean_d50_pm']:.1f} pm." if checks else ""
            self.say(f"Done: {reason}.{judged}", "good")
        elif status == "stopped":
            words = f"Stopped: {reason}. {self._beam_words()} No further writes."
            self.say(words + self._left(result), "bad")
        else:
            self.say(f"{status.capitalize()}: {reason}.{self._left(result)}", "bad")

    @staticmethod
    def _left(result: dict[str, Any]) -> str:
        """A fine tune cut short says what it leaves, and how to take it back."""
        left = result.get("left")
        if not left:
            return ""
        return f" Still standing from it: {left}. Run it again on a fresh area, or reload."

    def _run_refused(self, text: str) -> None:
        self.say(f"Refused: {text}", "bad")

    def _run_finished(self) -> None:
        if self.thread_ is not None:
            self.thread_.wait(2000)
        self._set_busy(False)
        self.start_button.setText(self._start_text())
        self.idle_box.setChecked(False)  # the operator's word was for that run
        self.refresh()
        if self._closing:
            self._close_if_waiting()
        else:
            self.refresh_status()

    def answer_write(self, write: WriteView, yes: bool) -> None:
        if self.approver is not None:
            self.approver.answer(write.round, write.term, yes)

    def press_stop(self) -> None:
        if self.watch is not None:
            if self.stop_file is not None:
                self.stop_file.write_text("stop", encoding="utf-8")
                self.say(f"Stop file written: {self.stop_file}", "bad")
            return
        if self.running and self.stop_signal is not None:
            self.stop_signal.request()
            self.say(
                "Stopping. The beam blanks now; a running tableau ends on the blanked beam.", "bad"
            )
            return
        if self._undo_stop is not None:
            self._undo_stop.request()
            self.say("Stopping: no further undo goes out.", "bad")
        if self.backends is not None:
            words = self._beam_words()
            column = self.backends.column
            self._run_task(column.blank, lambda _: self.say(words, "bad"))
            self.refresh_status()

    # -- what a press does ----------------------------------------------------------------

    def press_undo(self, every: bool) -> None:
        if self.running or self.backends is None or self.paths is None:
            return
        backends, paths, idle = self.backends, self.paths, self.idle_box.isChecked()
        stop = StopSignal(self.stop_file)
        self._undo_stop = stop
        self._set_busy(True)

        def over() -> None:
            self._undo_stop = None
            self._set_busy(False)
            self.refresh_status()

        def done(entries: list) -> None:
            stopped = " Stopped there." if stop.engaged() else ""
            self.say(
                f"Undid {len(entries)} writes.{stopped}" if entries else f"Nothing undone.{stopped}"
            )
            over()

        def failed(text: str) -> None:
            self.say(text, "bad")
            over()

        self._run_task(
            lambda: undo(backends, paths, every=every, gui_idle=idle, stop=stop), done, failed
        )

    def _confirm_undo_all(self) -> None:
        answer = QMessageBox.question(
            self, "Undo all", "Send the inverse of every open write in the ledger?"
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.press_undo(True)

    def _confirm_rebase(self) -> None:
        gateway = getattr(self.backends.corrector, "gateway", None) if self.backends else None
        if gateway is None:
            answer = QMessageBox.question(
                self,
                "Rebase",
                "Has the corrector been reloaded by other means? The ledger will forget every "
                "write before now, so they can no longer be undone from here.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.press_rebase()

    def press_rebase(self) -> None:
        if self.running or self.backends is None or self.paths is None:
            return
        backends, paths = self.backends, self.paths
        gateway = getattr(backends.corrector, "gateway", None)

        def job() -> Any:
            if gateway is not None:
                gateway.reload()
            return rebase(backends, paths, "simulated reload" if gateway else "the operator")

        def done(_entry: Any) -> None:
            self.model = RunModel()
            self._selected, self._follow = None, True
            self.say("Simulator reloaded." if gateway else "Ledger rebased.")
            self.refresh()
            self.refresh_status()

        self._run_task(job, done)

    def open_report(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Run report")
        dialog.resize(860, 560)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(run_report(self.model) if self.model.meta else "No run yet.")
        text.setReadOnly(True)
        text.setFont(mono_font(12))
        layout.addWidget(text)
        if self._last_record:
            record = muted(f"Record: {self._last_record}", 11)
            record.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(record)
        self.report_dialog = dialog
        dialog.show()

    def poll_watch(self) -> None:
        for event in self._tail.poll():
            self.on_event(event)

    # -- showing --------------------------------------------------------------------------

    def say(self, text: str, tone: str | None = None) -> None:
        self.banner.setText(text)
        self.banner.setVisible(bool(text))
        ink, fill = _TONES[tone]
        self.banner.setStyleSheet(
            f"color: {ink}; background: {fill}; border-radius: 8px; padding: 8px 12px;"
        )

    def _is_fine(self) -> bool:
        if self.model.meta:
            return self.model.is_fine
        return self.watch is None and self._mode() == "fine"

    @staticmethod
    def _what_it_did(model: RunModel) -> list[str]:
        """What a fine tune moved and what it decided, in a few lines."""
        lines = []
        written = model.end.get("written")
        if written:
            lines.append(f"A2 written: {nice(show_value('A2', np.array(written)))}")
        stig = [k for k in model.knobs if k.get("name") == "stig"]
        if stig:
            dx = stig[-1]["after"][0] - stig[0]["before"][0]
            dy = stig[-1]["after"][1] - stig[0]["before"][1]
            lines.append(f"Stigmator moved by ({dx:+.5f}, {dy:+.5f})")
        focus = [k for k in model.knobs if k.get("name") == "focus"]
        if focus:
            moved = (focus[-1]["after"][0] - focus[0]["before"][0]) * 1e9
            lines.append(f"Objective moved by {moved:+.1f} nm")
        lines.extend(nice(note) for note in model.notes)
        return lines

    def _refresh_fine(self, model: RunModel) -> None:
        stacks = [v for v in model.looks if v.focus_m is None]
        first = stacks[0] if stacks else None
        final = next((v for v in stacks if v.tag == "final"), None)
        now_shown = final or self._newest_frame(model, first)
        self.fine_page.show_run(
            first, now_shown, finished=final is not None, lines=self._what_it_did(model)
        )
        self.hero.show_fine(first, final, model.last_t_min, model.dose_total)
        self.hero.show_totals(
            model.writes_sent() if model.meta else None, model.beam_s if model.meta else None
        )
        self._show_activity(model)
        self.report_button.setEnabled(bool(model.meta))

    @staticmethod
    def _newest_frame(model: RunModel, first: LookView | None) -> LookView | None:
        """What has just been scanned, stack or single frame, unless that is still the first."""
        newest = model.looks[-1] if model.looks else None
        if model.scores and (newest is None or model.scores[-1]["t_min"] > newest.t_min):
            s = model.scores[-1]
            newest = LookView(
                round=str(s["round"]), tag=str(s["tag"]), t_min=float(s["t_min"]), shapes={},
                score=float(s["score"]), px_nm=float(s["px_nm"]), image=s.get("image"),
            )
        return None if newest is first else newest

    def _show_page(self, fine: bool) -> None:
        self.page_stack.setCurrentIndex(1 if fine else 0)

    def select_round(self, label: str) -> None:
        self._selected = label
        self._follow = False
        self.refresh()

    def _mean_round(self) -> RoundView | None:
        checks = self.model.checks
        if not checks or "mean_state" not in checks:
            return None
        last = [r for r in self.model.rounds if r.is_check]
        return RoundView(
            label=MEAN_LABEL,
            kind="Check",
            t_min=last[-1].t_min if last else 0.0,
            d50_pm=float(checks["mean_d50_pm"]),
            state=dict(checks["mean_state"]),
        )

    def _current(self, mean: RoundView | None) -> RoundView | None:
        if self._selected == MEAN_LABEL and mean is not None:
            return mean
        if self._selected is not None:
            found = self.model.round_named(self._selected)
            if found is not None:
                return found
        return self.model.rounds[-1] if self.model.rounds else None

    def refresh(self) -> None:
        model = self.model
        fine = self._is_fine()
        self._show_page(fine)
        if fine:
            self._refresh_fine(model)
            return
        mean = self._mean_round()
        current = self._current(mean)
        self.plot.show_run(model.rounds, mean, current)
        self.probe.show_round(current)
        goal = model.config.get("goal_pm")
        tuned = [r for r in model.rounds if not r.is_check]
        self.hero.show_round(current, goal, tuned[-1].dose_total if tuned else None)
        self.hero.show_totals(
            model.writes_sent() if model.meta else None, model.beam_s if model.meta else None
        )
        self._show_activity(model)
        exposure = model.config.get("exposure_s")
        sigma = self.profile.sigma(exposure)
        floor = self.profile.planner.noise_floor_sigmas
        self.table.show_state(
            None if current is None else current.state, self.profile.targets_m, sigma, floor
        )
        if current is None:
            self.table_title.setText("Reading")
            self.writes_title.setText("Writes")
            self.writes_panel.show_round(None, note="Nothing yet.")
        else:
            kind = kind_text(current)
            self.table_title.setText(f"{current.label} \u00b7 {kind}" if kind else current.label)
            has_writes = bool(current.writes)
            self.writes_title.setText(
                "Planned writes, with the reason for each" if has_writes else "Writes"
            )
            note = "Checks only: nothing written." if current.is_check else "No writes."
            self.writes_panel.can_answer = self.approver is not None and self.watch is None
            self.writes_panel.show_round(current, note=note)
        self.report_button.setEnabled(bool(model.meta))
        if model.meta:
            self.summary.setText(
                f"{model.writes_sent()} writes this run, beam open {model.beam_s:.0f} s"
            )

    def _show_activity(self, model: RunModel) -> None:
        status = model.status
        if status == "not started":
            self.activity.show_state(None, "Ready")
        elif status == "running":
            self.activity.show_warning(model.activity or "Running")
        elif status == "done":
            self.activity.show_state(True, "Done")
        else:
            self.activity.show_state(False, status.capitalize())

    def _busy(self) -> bool:
        return self.running or any(t.isRunning() for t in self._tasks)

    def _close_if_waiting(self) -> None:
        if self._closing and not self._busy():
            self.close()

    def closeEvent(self, event: Any) -> None:
        """Close only once nothing is running: a run's record must get its end, and a tableau cannot
        be cut short. Asking to close is a stop, so the wait is at most one tableau."""
        if not self._busy():
            event.accept()
            return
        self._closing = True
        if self.stop_signal is not None and self.running:
            self.stop_signal.request("the window closed")
        if self._undo_stop is not None:
            self._undo_stop.request("the window closed")
        self.say("Closing as soon as the running call returns. The beam blanks now.", "bad")
        event.ignore()


def run_window(args: Any) -> int:
    """The command line's ``probetune gui``."""
    if QApplication.instance() is None:
        # Sharp text at 125 % and 150 %, which is how a microscope PC usually runs.
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("probetune")
    app.setStyle("Fusion")
    app.setWindowIcon(app_icon())
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):  # the same window on a dark-mode desktop, Qt 6.8 and later
        hints.setColorScheme(Qt.ColorScheme.Light)
    profile = Profile.load(args.profile, policy=args.policy, response=getattr(args, "response", None))
    if args.watch is None and args.backend is None:
        raise ProbetuneError("the window needs --backend sim or ceos, or --watch RECORD")
    if args.backend == "ceos" and not args.host:
        raise ProbetuneError("--backend ceos needs --host")
    stop_file = args.stop_file or profile.policy.stop_file
    connector = Connector(
        profile,
        state_dir=args.state_dir,
        ledger=args.ledger,
        host=args.host,
        port=args.port,
        autoscript_host=args.autoscript_host,
        autoscript_port=args.autoscript_port,
        scenario=args.scenario,
        seed=args.seed,
        speed=args.speed,
        stop_file=None if stop_file is None else Path(stop_file),
        initial=args.backend or "sim",
    )
    window = TuneWindow(connector, watch=args.watch, stop_file=connector.stop_file)
    window.show()
    return app.exec()


__all__ = ["Connector", "TuneWindow", "run_window"]
