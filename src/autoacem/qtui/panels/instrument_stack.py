"""The Instrument dock's content: the column board folded into a one-line header.

The board (DESIGN §4.0, the manual dock's discipline) says whether the column
can be trusted; the instrument panel is where the operator acts on it. The
board's verdict is one line at the top of the Instrument dock (lamp, three
facts, the read time) and the full board unfolds under it on a click, so
column state stays readable while a workflow is being set up.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .column_board import ColumnBoardPanel

#: How tall the unfolded board may grow before it scrolls, so the instrument
#: controls below it never lose the dock.
_BOARD_MAX_PX = 320


class InstrumentStack(QWidget):
    """Header (folded column board) over the instrument controls."""

    expanded_changed = Signal(bool)
    #: The operator folded or unfolded it by hand: what a preference remembers.
    toggled_by_user = Signal(bool)

    def __init__(
        self,
        column_board: ColumnBoardPanel,
        instrument_panel: QWidget,
        *,
        expanded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._board = column_board
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QWidget()
        header.setObjectName("columnHeader")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(header)
        row.setContentsMargins(6, 3, 6, 3)
        row.setSpacing(6)
        self._toggle = QToolButton()
        self._toggle.setAutoRaise(True)
        self._toggle.setCheckable(True)
        self._toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._toggle.setToolTip("Unfold the column board")
        self._toggle.toggled.connect(self.set_expanded)
        self._toggle.clicked.connect(lambda checked: self.toggled_by_user.emit(bool(checked)))
        row.addWidget(self._toggle)
        self._summary = QLabel("Column — not read yet")
        self._summary.setObjectName("colUnknown")
        self._summary.setTextFormat(Qt.TextFormat.PlainText)
        self._summary.setWordWrap(True)
        row.addWidget(self._summary, 1)
        layout.addWidget(header)

        self._board_scroll = QScrollArea()
        self._board_scroll.setWidget(column_board)
        self._board_scroll.setWidgetResizable(True)
        self._board_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._board_scroll.setMaximumHeight(_BOARD_MAX_PX)
        layout.addWidget(self._board_scroll)

        instrument_scroll = QScrollArea()
        instrument_scroll.setWidget(instrument_panel)
        instrument_scroll.setWidgetResizable(True)
        instrument_scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(instrument_scroll, 1)

        column_board.rendered.connect(self.refresh_summary)
        self._toggle.setChecked(expanded)
        self.set_expanded(expanded)
        self.refresh_summary()

    @property
    def expanded(self) -> bool:
        return self._board_scroll.isVisibleTo(self)

    def set_expanded(self, expanded: bool) -> None:
        self._board_scroll.setVisible(expanded)
        self._toggle.setText("▾" if expanded else "▸")
        if self._toggle.isChecked() != expanded:
            self._toggle.setChecked(expanded)
        self.expanded_changed.emit(expanded)

    def refresh_summary(self) -> None:
        text, role = self._board.summary()
        self._summary.setText(text)
        if self._summary.objectName() != role:
            self._summary.setObjectName(role)
            style = self._summary.style()
            style.unpolish(self._summary)
            style.polish(self._summary)

    def summary_text(self) -> str:
        return self._summary.text()

    def set_theme(self, dark: bool) -> None:
        """No-op: the board and the instrument panel are themed by the console."""


__all__ = ["InstrumentStack"]
