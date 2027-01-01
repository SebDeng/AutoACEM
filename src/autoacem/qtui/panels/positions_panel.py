"""Positions panel: the saved-stage-point registry the console keeps.

The scripting interface has no call that registers a stage position, so the
console keeps them: every completed survey rung banks
its important points — edge anchor, tooth roots, lamellae — and this panel
lists them with their provenance. Selecting one asks the console to show it
on the visible frame; **Go to** asks for a real stage move, which the
console owns and guards. The panel itself never touches the microscope or
the store — it displays and asks, exactly like the results gallery.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...positions import SavedPosition

_UM = 1e-6


def _caption(position: SavedPosition) -> str:
    source = position.recipe or "manual"
    return (
        f"{position.label}\n"
        f"({position.x_m / _UM:.1f}, {position.y_m / _UM:.1f}) um · {source}"
    )


class PositionsPanel(QWidget):
    """List of banked stage points; asks the console to show or drive to one."""

    position_selected = Signal(object)
    goto_requested = Signal(object)
    delete_requested = Signal(object)
    rename_requested = Signal(object)
    #: Bank wherever the stage currently stands, under an operator-given name.
    bank_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._list = QListWidget()
        self._list.setAlternatingRowColors(True)
        self._list.currentItemChanged.connect(self._on_current_changed)
        layout.addWidget(self._list)

        buttons = QHBoxLayout()
        self._bank_button = QPushButton("Bank here")
        self._bank_button.setToolTip("Save the stage's current position under a name")
        self._bank_button.clicked.connect(self.bank_requested.emit)
        self._goto_button = QPushButton("Go to")
        self._goto_button.setToolTip("Drive the stage to the selected saved position")
        self._goto_button.clicked.connect(lambda: self._emit_for_current(self.goto_requested))
        self._rename_button = QPushButton("Rename")
        self._rename_button.setToolTip("Relabel the selected saved position")
        self._rename_button.clicked.connect(
            lambda: self._emit_for_current(self.rename_requested)
        )
        self._delete_button = QPushButton("Delete")
        self._delete_button.setToolTip("Forget the selected saved position")
        self._delete_button.clicked.connect(
            lambda: self._emit_for_current(self.delete_requested)
        )
        buttons.addWidget(self._bank_button)
        buttons.addWidget(self._goto_button)
        buttons.addWidget(self._rename_button)
        buttons.addWidget(self._delete_button)
        layout.addLayout(buttons)
        self._sync_buttons()

    def refresh(self, positions: Sequence[SavedPosition]) -> None:
        selected = self.selected_position()
        self._list.clear()
        for position in positions:
            item = QListWidgetItem(_caption(position))
            item.setToolTip(
                f"{position.kind} · saved {position.saved_at:%H:%M:%S}"
                + (f" · {position.data_key}" if position.data_key else "")
            )
            item.setData(Qt.ItemDataRole.UserRole, position)
            self._list.addItem(item)
            if selected is not None and position.position_id == selected.position_id:
                self._list.setCurrentItem(item)
        self._sync_buttons()

    def selected_position(self) -> SavedPosition | None:
        item = self._list.currentItem()
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    def _emit_for_current(self, signal: Signal) -> None:
        position = self.selected_position()
        if position is not None:
            signal.emit(position)

    def _on_current_changed(self, current: QListWidgetItem | None, _prev: object) -> None:
        self._sync_buttons()
        if current is not None:
            self.position_selected.emit(current.data(Qt.ItemDataRole.UserRole))

    def _sync_buttons(self) -> None:
        has_selection = self._list.currentItem() is not None
        self._goto_button.setEnabled(has_selection)
        self._rename_button.setEnabled(has_selection)
        self._delete_button.setEnabled(has_selection)

    def set_theme(self, dark: bool) -> None:
        """No-op: the app-wide QSS already styles QListWidget and buttons."""


__all__ = ["PositionsPanel"]
