"""The console's glance line and its log drawer handle.

Two kinds of thing used to live in docks: what the operator *acts on* (run a
workflow, browse results, bank a position, submit a reconstruction) and what
they only *glance at* (is the column trusted, is a GPU held, how many tasks
are running, what just happened). The second kind belongs on one line —
the status bar — as segments that say the fact and open the panel when
clicked. The log is the same story: one line with the last event and an
unread badge, and the full drawer only when asked for.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QMouseEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolButton, QWidget

if TYPE_CHECKING:
    from ...events import Event


class StatusSegment(QLabel):
    """One fact on the status bar; a click opens where it comes from."""

    clicked = Signal()

    def __init__(self, text: str = "", *, tooltip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("statusSegment")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if tooltip:
            self.setToolTip(tooltip)

    def set_state(self, text: str, role: str | None = None, *, tooltip: str | None = None) -> None:
        """Retext, and restyle by objectName role (``colOk``, ``colAttention``, ``colHeld``…)."""
        self.setText(text)
        if tooltip is not None:
            self.setToolTip(tooltip)
        name = role or "statusSegment"
        if self.objectName() != name:
            self.setObjectName(name)
            style = self.style()
            style.unpolish(self)
            style.polish(self)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class LogStrip(QWidget):
    """One line under the workspace: the last event, an unread count, a handle to the
    drawer — and at its right end a handle to the Claude terminal (DESIGN §3.26)."""

    toggle_requested = Signal()
    claude_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("logStrip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._unread = 0
        self._drawer_open = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 2)
        layout.setSpacing(10)
        self._handle = QToolButton()
        self._handle.setText("▸ Log")
        self._handle.setAutoRaise(True)
        self._handle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._handle.setToolTip("Show or hide the acquisition log")
        self._handle.clicked.connect(self.toggle_requested.emit)
        layout.addWidget(self._handle)
        self._last = QLabel("")
        self._last.setObjectName("dimLabel")
        self._last.setTextFormat(Qt.TextFormat.PlainText)
        font = QFont("Consolas")
        font.setPointSize(8)
        self._last.setFont(font)
        layout.addWidget(self._last, 1)
        self._badge = QLabel("")
        self._badge.setObjectName("logBadge")
        self._badge.setTextFormat(Qt.TextFormat.PlainText)
        self._badge.hide()
        layout.addWidget(self._badge)
        self._claude_handle = QToolButton()
        self._claude_handle.setText("▸ Claude")
        self._claude_handle.setAutoRaise(True)
        self._claude_handle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._claude_handle.setToolTip("Show or hide the Claude terminal (Ctrl+`)")
        self._claude_handle.clicked.connect(self.claude_requested.emit)
        layout.addWidget(self._claude_handle)

    def append_event(self, event: Event) -> None:
        """The newest line; counted as unread while the drawer is shut."""
        stamp = event.time.astimezone().strftime("%H:%M:%S")
        line = f"{stamp}  {event.kind}"
        name = event.payload.get("name") or event.payload.get("task_id")
        if name:
            line = f"{line}  {name}"
        self._last.setText(line)
        if not self._drawer_open:
            self._unread += 1
            self._badge.setText(f"{self._unread} new")
            self._badge.show()

    def set_drawer_open(self, open_: bool) -> None:
        self._drawer_open = open_
        self._handle.setText("▾ Log" if open_ else "▸ Log")
        if open_:
            self._unread = 0
            self._badge.hide()

    def set_claude_open(self, open_: bool) -> None:
        self._claude_handle.setText("▾ Claude" if open_ else "▸ Claude")

    @property
    def unread(self) -> int:
        return self._unread

    def set_theme(self, dark: bool) -> None:
        """No-op: the app-wide QSS styles the strip by objectName."""


__all__ = ["LogStrip", "StatusSegment"]
