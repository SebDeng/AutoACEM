"""Frame metadata inspector — flat Property/Value tree of a FrameMetadata.

Trust the metadata over script variables (types.py): this panel shows exactly
what travelled with the frame, SI values human-scaled by ``forms.format_si``.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...instrument.types import FrameMetadata
from ..forms import field_label, format_si


class MetadataPanel(QWidget):
    """Two-column tree of the current frame's metadata."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tree = QTreeWidget()
        self._tree.setColumnCount(2)
        self._tree.setHeaderLabels(["Property", "Value"])
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._tree.setUniformRowHeights(True)
        self._tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._tree.header().setStretchLastSection(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._tree)

    def show_metadata(self, metadata: FrameMetadata | None) -> None:
        """Populate from ``metadata``; ``None`` clears the tree."""
        self._tree.clear()
        if metadata is None:
            return
        root = self._tree.invisibleRootItem()
        for key, value in metadata.model_dump(mode="json").items():
            self._add_entry(root, key, value)
        self._tree.expandAll()

    def _add_entry(self, parent: QTreeWidgetItem, key: str, value: Any) -> None:
        item = QTreeWidgetItem(parent)
        item.setText(0, field_label(key))
        if isinstance(value, dict):
            if not value:
                item.setText(1, "—")
                return
            for child_key, child_value in value.items():
                self._add_entry(item, child_key, child_value)
        else:
            item.setText(1, "—" if value is None else format_si(key, value))

    def set_theme(self, dark: bool) -> None:
        """No-op: the app-wide QSS already styles QTreeWidget for both themes."""


__all__ = ["MetadataPanel"]
