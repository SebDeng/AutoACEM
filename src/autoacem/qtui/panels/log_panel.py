"""Event log panel: a bounded, monospaced tail of the event bus.

The block count is capped at 1000 (DESIGN 4.0: bounded DOM/document growth)
so an overnight run cannot balloon the console's memory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

if TYPE_CHECKING:
    from ...events import Event

_MAX_BLOCKS = 1000


class LogPanel(QWidget):
    """Read-only rolling log of bus events, newest at the bottom."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._view = QPlainTextEdit()
        self._view.setReadOnly(True)
        font = QFont("Consolas")
        font.setPointSize(8)
        self._view.setFont(font)
        self._view.document().setMaximumBlockCount(_MAX_BLOCKS)
        layout.addWidget(self._view)

    def append_event(self, event: Event) -> None:
        """Append one line: "HH:MM:SS  kind  command-name-if-any"."""
        stamp = event.time.astimezone().strftime("%H:%M:%S")
        line = f"{stamp}  {event.kind}"
        if event.kind == "command":
            name = event.payload.get("name")
            if name:
                line = f"{line}  {name}"
        self._view.appendPlainText(line)
        scrollbar = self._view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def clear(self) -> None:
        self._view.clear()

    def set_theme(self, dark: bool) -> None:
        """No-op: the app-wide QSS already styles QPlainTextEdit."""


__all__ = ["LogPanel"]
