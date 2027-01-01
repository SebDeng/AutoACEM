"""Column board: is this console attached to the column I think it is, and is
that column in a state I can trust right now?

One glance, no parameters, no writes. The board renders a
:class:`~autoacem.status.ColumnStatus` and nothing else — all the reading and
all the degradation logic lives in that Qt-free module, which is also what
``autoacem status`` prints on a machine with no working GUI stack.

Three properties are load-bearing:

* **It never touches the wire while a run is active.** Not a throttle, a hard
  rule. There is no lock anywhere in ``adapters/`` and one client object is
  held by the run's worker thread, so a GUI-thread read during a run is a
  second unsynchronised user of one socket — protocol corruption, not queue
  unfairness. And a read that blocks has no timeout here, so it freezes
  repaint, Stop and closeEvent alike.
* **It has no timer.** It reads when the console tells it to: at build, when
  the operator presses the Instrument dock's Sync or this board's Read now,
  and after a run finishes. A status board is not worth a background thread
  unless the column's round-trip latency is known to be small.
* **It never renders a value it did not just earn.** A reading older than five
  minutes, or taken before a run that has since touched the column, is drawn
  dim with its timestamp — never green.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...instrument.types import utc_now
from ...status import GROUPS, NOT_YET_READABLE, ColumnStatus, StatusEntry

if TYPE_CHECKING:
    from collections.abc import Callable

#: objectName per state, matching the QSS roles in theme.py. Glyph as well as
#: colour: the board has to survive a colour-blind operator and a glance from
#: across the room, and QSS colour alone gives neither.
_ROLES: dict[str, tuple[str, str]] = {
    "ok": ("colOk", "●"),
    "attention": ("colAttention", "▲"),
    "unknown": ("colUnknown", "○"),
    "absent": ("colAbsent", "—"),
}

#: Past this, a reading is history rather than status.
_STALE_AFTER = timedelta(minutes=5)

#: How often the board re-draws itself to notice its own reading going stale.
#:
#: This timer costs ZERO round trips — it calls _render, never the reader — so
#: it does not contradict the no-polling rule above. Without it the staleness
#: rule was unreachable: _render ran only on refresh() and set_running(), so a
#: reading an hour old still sat there green.
_REPAINT_MS = 30_000

_BANNER = {
    "ok": "column answering",
    "attention": "something wants a look",
    "unknown": "part of the column is not answering",
}


class ColumnBoardPanel(QWidget):
    """Read-only indicator board for the instrument behind this console."""

    #: Emitted after every render, so a one-line summary elsewhere can follow.
    rendered = Signal()

    def __init__(
        self,
        read: Callable[[], ColumnStatus],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._read = read
        self._status: ColumnStatus | None = None
        self._running = False
        self._rows: dict[str, tuple[QLabel, QLabel]] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self._banner = QLabel("not read yet")
        self._banner.setWordWrap(True)
        self._banner.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self._banner)

        self._groups: dict[str, QGroupBox] = {}
        self._forms: dict[str, QFormLayout] = {}
        for group in GROUPS:
            box = QGroupBox(group)
            form = QFormLayout(box)
            form.setContentsMargins(8, 6, 8, 6)
            form.setVerticalSpacing(3)
            box.setVisible(False)  # nothing to show until the first read
            layout.addWidget(box)
            self._groups[group] = box
            self._forms[group] = form

        self._read_button = QPushButton("Read now")
        self._read_button.setToolTip(
            "Read the column's state again. Read-only: nothing here writes.\n"
            "Disabled while a run owns the instrument — the adapters are not "
            "thread-safe, so a read from this thread during a run is a second "
            "user of one socket, not merely an impolite one."
        )
        self._read_button.clicked.connect(self.refresh)
        layout.addWidget(self._read_button)

        self._repaint_timer = QTimer(self)
        self._repaint_timer.setInterval(_REPAINT_MS)
        self._repaint_timer.timeout.connect(self._render)
        self._repaint_timer.start()

        self._footer = QLabel("Not readable yet: " + ", ".join(NOT_YET_READABLE))
        self._footer.setObjectName("dimLabel")
        self._footer.setWordWrap(True)
        self._footer.setTextFormat(Qt.TextFormat.PlainText)
        self._footer.setToolTip(
            "No verified attribute path exists for these in this repository, "
            "and on this server an unknown attribute access RAISES — so they "
            "are listed rather than guessed at. A line moves from here to a "
            "real indicator once its attribute path is verified on a column."
        )
        layout.addWidget(self._footer)
        layout.addStretch(1)

    # -- reading -------------------------------------------------------------

    def refresh(self) -> None:
        """Read the column once and render it. Never raises.

        Refused outright while a run is active: see the module docstring. The
        refusal is silent-by-design in the sense that it does not clear what is
        on screen — the last reading stays, drawn as held.
        """
        if self._running:
            return
        try:
            self._status = self._read()
        except Exception as exc:  # noqa: BLE001 — a status read may not take the window down
            # read_column_status degrades per field and is not supposed to get
            # here, but this is a Qt slot AND it runs inside the console's
            # constructor: one escaped exception means no window at all.
            self._banner.setObjectName("colUnknown")
            self._banner.setText(f"could not read the column: {exc}")
            self._repolish(self._banner)
            return
        self._render()

    def set_running(self, running: bool) -> None:
        """Lock the board while a recipe run owns the instrument."""
        self._running = running
        self._read_button.setEnabled(not running)
        self._render()

    def status(self) -> ColumnStatus | None:
        """The last reading, for tests and for the markdown export."""
        return self._status

    # -- rendering -----------------------------------------------------------

    def _held(self) -> bool:
        """True when what is on screen must not be read as current."""
        if self._status is None:
            return False
        if self._running:
            return True
        return utc_now() - self._status.taken_at > _STALE_AFTER

    def _render(self) -> None:
        status = self._status
        if status is None:
            self._banner.setObjectName("colUnknown")
            self._banner.setText("not read yet")
            self._repolish(self._banner)
            self.rendered.emit()
            return

        stamp = status.taken_at.astimezone().strftime("%H:%M:%S")
        held = self._held()
        if held:
            reason = "run in progress" if self._running else "no read for a while"
            self._banner.setObjectName("colHeld")
            self._banner.setText(f"HELD — {reason}; values as of {stamp}")
        else:
            self._banner.setObjectName(_ROLES[status.worst][0])
            self._banner.setText(f"{_BANNER[status.worst]} — read {stamp}")
        self._repolish(self._banner)

        live: set[str] = set()
        for group in GROUPS:
            entries = status.by_group(group)
            self._groups[group].setVisible(bool(entries))
            for entry in entries:
                self._set_row(group, entry, held=held)
                live.add(entry.key)
        # Any row this reading did not produce is history. Leaving it on screen
        # showing its old value — and its old lamp — is the one thing this
        # board must never do.
        for key in set(self._rows) - live:
            lamp, value = self._rows.pop(key)
            lamp.setText("")
            value.setText("")
            lamp.setVisible(False)
            value.setVisible(False)
        self.rendered.emit()

    #: The facts the folded header quotes, in order, when the reading has them:
    #: key → how its value reads in one line.
    _SUMMARY_FACTS = (
        ("vacuum", "vacuum {value}"),
        ("mode", "{value}"),
        ("beam", "beam {value}"),
    )

    def summary(self, *, short: bool = False) -> tuple[str, str]:
        """One line for the folded header (or, ``short``, for the status bar): (text, role).

        Same discipline as the board: a held reading is dim whatever its
        state, and nothing is quoted that this reading did not produce.
        """
        status = self._status
        if status is None:
            return ("Column — not read yet", "colUnknown")
        stamp = status.taken_at.astimezone().strftime("%H:%M:%S")
        facts = []
        for key, template in self._SUMMARY_FACTS:
            entry = status.get(key)
            if entry is not None and entry.value:
                facts.append(template.format(value=entry.value.lower() if key != "mode" else entry.value))
        body = " · ".join(facts)
        if self._held():
            reason = "run in progress" if self._running else "no read for a while"
            if short:
                return (f"Column held ({reason})", "colHeld")
            text = f"Column HELD ({reason}) · {body} · as of {stamp}" if body else f"Column HELD ({reason}) · as of {stamp}"
            return (text, "colHeld")
        role, glyph = _ROLES[status.worst]
        if short:
            return (f"{glyph} Column: {_BANNER[status.worst]}", role)
        head = f"{glyph} Column {_BANNER[status.worst]}"
        text = f"{head} · {body} · read {stamp}" if body else f"{head} · read {stamp}"
        return (text, role)

    def _set_row(self, group: str, entry: StatusEntry, *, held: bool) -> None:
        row = self._rows.get(entry.key)
        if row is None:
            lamp = QLabel()
            lamp.setTextFormat(Qt.TextFormat.PlainText)
            value = QLabel()
            value.setWordWrap(True)
            value.setTextFormat(Qt.TextFormat.PlainText)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            container = QWidget()
            inner = QVBoxLayout(container)
            inner.setContentsMargins(0, 0, 0, 0)
            inner.setSpacing(0)
            inner.addWidget(value)
            self._forms[group].addRow(lamp, container)
            self._rows[entry.key] = (lamp, value)
            row = self._rows[entry.key]
        lamp, value = row

        role, glyph = _ROLES[entry.state]
        lamp.setText(f"{glyph} {entry.label}")
        # A held reading gets the dim role whatever its state: the operator's
        # correct action is identical for stale and for locked, namely do not
        # trust these numbers.
        lamp.setObjectName("colHeld" if held else role)
        self._repolish(lamp)
        value.setText(entry.value)
        tip = entry.detail
        if entry.source:
            tip = f"{tip}\n\nsource: {entry.source}" if tip else f"source: {entry.source}"
        lamp.setToolTip(tip)
        value.setToolTip(tip)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        """Make a changed objectName actually restyle the widget.

        Qt does not re-evaluate QSS on an objectName change by itself; this is
        the same unpolish/polish pair the status-bar lamp uses.
        """
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)

    def set_theme(self, dark: bool) -> None:
        """No-op: every colour here comes from the app-wide QSS roles."""


__all__ = ["ColumnBoardPanel"]
