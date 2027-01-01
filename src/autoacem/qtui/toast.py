"""A toast: one line in the workspace's corner for something that just finished.

A reconstruction that comes back while the operator is at the column should
not need the Compute panel open to be noticed, nor a modal to be dismissed:
a card in the bottom-right corner with the fact and one action, gone by
itself after a while.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

_MARGIN = 16


class Toast(QFrame):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("toast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._callback: Callable[[], None] | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)
        self._text = QLabel("")
        self._text.setTextFormat(Qt.TextFormat.PlainText)
        self._text.setWordWrap(True)
        layout.addWidget(self._text, 1)
        self._button = QPushButton("")
        self._button.clicked.connect(self._on_action)
        layout.addWidget(self._button)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        parent.installEventFilter(self)
        self.hide()

    def show_message(
        self,
        text: str,
        *,
        action: str | None = None,
        callback: Callable[[], None] | None = None,
        timeout_ms: int = 12_000,
    ) -> None:
        self._text.setText(text)
        self._callback = callback
        self._button.setText(action or "")
        self._button.setVisible(bool(action))
        self.adjustSize()
        self.place()
        self.show()
        self.raise_()
        self._timer.start(timeout_ms)

    def place(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        width = min(max(self.sizeHint().width(), 260), max(260, parent.width() - 2 * _MARGIN))
        self.resize(width, self.sizeHint().height())
        self.move(parent.width() - width - _MARGIN, parent.height() - self.height() - _MARGIN)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # Qt override
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize and self.isVisible():
            self.place()
        return super().eventFilter(watched, event)

    def _on_action(self) -> None:
        self._timer.stop()
        self.hide()
        if self._callback is not None:
            self._callback()

    @property
    def message(self) -> str:
        return self._text.text()


__all__ = ["Toast"]
