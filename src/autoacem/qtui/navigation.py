"""Searchable navigation over recipe metadata and the console's existing actions.

Opening a workflow prepares its form; it never starts an acquisition. Entries
keep live availability predicates so an open palette cannot bypass a run lock.
Only pinned entry IDs are persisted, in operator preferences rather than a session.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QModelIndex, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QKeyEvent, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from .theme import console_settings, palette

if TYPE_CHECKING:
    from ..recipes.engine import Recipe

_PIN_KEY = "navigation/pinned"
_CATEGORY_TITLES = {
    "acquire": "Acquire",
    "survey": "Survey",
    "tuning": "Tune",
    "series": "Series",
    "engineer": "Engineer",
}


def recipe_title(name: str, recipe: type[Recipe]) -> str:
    """Use the registry's operator-facing name, including extension recipes."""
    doc = (recipe.__dict__.get("__doc__") or "").strip()
    return recipe.title or (doc.splitlines()[0] if doc else name)


@dataclass(frozen=True)
class NavigationEntry:
    key: str
    title: str
    description: str
    category: str
    activate: Callable[[], object]
    available: Callable[[], bool] = lambda: True
    keywords: str = ""
    shortcut: str = ""
    button: str = "Open"


def workflow_entries(
    recipes: Mapping[str, type[Recipe]],
    select: Callable[[str], object],
    available: Callable[[], bool] = lambda: True,
) -> list[NavigationEntry]:
    return [
        NavigationEntry(
            key=f"workflow:{name}",
            title=recipe_title(name, recipe),
            description=recipe.summary,
            category=_CATEGORY_TITLES.get(recipe.category, recipe.category.title()),
            activate=lambda name=name: select(name),
            available=available,
            keywords=f"{name} {recipe.optical_mode.value} workflow",
            shortcut=recipe.optical_mode.value.upper(),
            button="Configure workflow",
        )
        for name, recipe in recipes.items()
    ]


class _EntryDelegate(QStyledItemDelegate):
    """Two readable lines per result, with a separate category/shortcut line."""

    def __init__(self, dark: bool, parent: QWidget) -> None:
        super().__init__(parent)
        self._palette = palette(dark)

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(320, 86)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        from PySide6.QtWidgets import QStyle

        entry: NavigationEntry = index.data(Qt.ItemDataRole.UserRole)
        pinned = bool(index.data(Qt.ItemDataRole.UserRole + 1))
        p = self._palette
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        enabled = entry.available()
        painter.save()
        rect = option.rect.adjusted(2, 2, -2, -2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.panel_2 if selected else p.panel))
        painter.drawRoundedRect(rect, 7, 7)
        if selected:
            painter.setBrush(QColor(p.accent))
            painter.drawRoundedRect(
                QRect(rect.left(), rect.top() + 12, 3, rect.height() - 24), 1, 1
            )
        text_rect = rect.adjusted(14, 7, -14, -7)
        font = option.font
        font.setPointSizeF(8.0)
        painter.setFont(font)
        painter.setPen(QColor(p.active if enabled else p.dim))
        meta = f"{'PINNED  ·  ' if pinned else ''}{entry.category.upper()}"
        if entry.shortcut:
            meta += f"  ·  {entry.shortcut}"
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignTop, meta)
        font.setPointSizeF(11.0)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(p.text if enabled else p.dim))
        title = painter.fontMetrics().elidedText(
            entry.title, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(text_rect.adjusted(0, 20, 0, 0), Qt.AlignmentFlag.AlignTop, title)
        font.setPointSizeF(9.0)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor(p.dim))
        description = (
            entry.description if enabled else "Unavailable while running or on this backend"
        )
        description = painter.fontMetrics().elidedText(
            description, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(text_rect.adjusted(0, 45, 0, 0), Qt.AlignmentFlag.AlignTop, description)
        painter.restore()


class CommandPalette(QDialog):
    """Modeless command browser with categories, keyboard navigation and pins."""

    def __init__(
        self,
        entries: list[NavigationEntry],
        parent: QWidget | None = None,
        *,
        dark: bool = False,
        workflows_only: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Workflows" if workflows_only else "Command center")
        self.setObjectName("commandPalette")
        self.resize(840, 590)
        self.setMinimumSize(600, 440)
        self._entries = {entry.key: entry for entry in entries}
        self._settings = console_settings()
        try:
            saved = json.loads(str(self._settings.value(_PIN_KEY, "[]")))
        except (ValueError, TypeError):
            saved = []
        self._pins = (
            {key for key in saved if isinstance(key, str)} if isinstance(saved, list) else set()
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(14)
        heading = QLabel("Workflows" if workflows_only else "Command center")
        heading.setObjectName("navigationTitle")
        layout.addWidget(heading)
        subtitle = QLabel(
            "Choose a workflow, then adjust its parameters in the side panel."
            if workflows_only
            else "Find a workflow, open a panel, or adjust your workspace."
        )
        subtitle.setObjectName("dimLabel")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        self.search = QLineEdit()
        self.search.setPlaceholderText(
            "Search workflows…" if workflows_only else "Search commands…"
        )
        self.search.setAccessibleName("Search workflows" if workflows_only else "Search commands")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumHeight(40)
        self.search.installEventFilter(self)
        layout.addWidget(self.search)

        body = QHBoxLayout()
        body.setSpacing(16)
        self.categories = QListWidget()
        self.categories.setObjectName("navigationCategories")
        self.categories.setFixedWidth(140)
        categories = list(dict.fromkeys(e.category for e in entries))
        order = [*_CATEGORY_TITLES.values(), "Session", "Workspace", "Panels", "Twin", "Settings"]
        categories.sort(
            key=lambda category: order.index(category) if category in order else len(order)
        )
        for label, category in [
            ("All workflows" if workflows_only else "All commands", ""),
            ("Pinned", "__pinned__"),
            *((category, category) for category in categories),
        ]:
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, category)
            item.setSizeHint(QSize(136, 36))
            self.categories.addItem(item)
        self.categories.setCurrentRow(0)
        body.addWidget(self.categories)
        results_column = QVBoxLayout()
        self.results = QListWidget()
        self.results.setObjectName("navigationResults")
        self.results.setItemDelegate(_EntryDelegate(dark, self.results))
        self.results.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results.itemActivated.connect(lambda _item: self.activate_current())
        self.results.currentItemChanged.connect(self._selection_changed)
        results_column.addWidget(self.results)
        self.empty = QLabel("No matches. Try another word or category.")
        self.empty.setWordWrap(True)
        self.empty.setObjectName("dimLabel")
        results_column.addWidget(self.empty)
        body.addLayout(results_column, 1)
        layout.addLayout(body, 1)

        footer = QHBoxLayout()
        self.count = QLabel()
        self.count.setObjectName("dimLabel")
        footer.addWidget(self.count, 1)
        self.pin_button = QPushButton("Pin")
        self.pin_button.setCheckable(True)
        self.pin_button.setAutoDefault(False)
        self.pin_button.clicked.connect(self._toggle_pin)
        footer.addWidget(self.pin_button)
        self.open_button = QPushButton("Open")
        self.open_button.setObjectName("navigationOpen")
        self.open_button.setAutoDefault(False)
        self.open_button.clicked.connect(self.activate_current)
        footer.addWidget(self.open_button)
        layout.addLayout(footer)
        hint = QLabel("↑ ↓  Browse     Enter  Open     Esc  Close")
        hint.setObjectName("dimLabel")
        layout.addWidget(hint)
        self.search.textChanged.connect(self._refresh)
        self.categories.currentRowChanged.connect(self._refresh)
        # Availability predicates read UI state only, never the instrument.
        # A run may finish while this modeless browser remains open.
        self._availability_timer = QTimer(self)
        self._availability_timer.setInterval(250)
        self._availability_timer.timeout.connect(self._refresh_availability)
        self._availability_state: tuple[bool, ...] = ()
        self._refresh()

    def showEvent(self, event: QEvent) -> None:
        super().showEvent(event)
        self._availability_timer.start()
        self.search.setFocus()

    def hideEvent(self, event: QEvent) -> None:
        self._availability_timer.stop()
        super().hideEvent(event)

    def _refresh_availability(self) -> None:
        state = tuple(entry.available() for entry in self._entries.values())
        if state != self._availability_state:
            self._availability_state = state
            self._selection_changed()
            self.results.viewport().update()

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if (
            watched is self.search
            and isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.KeyPress
        ):
            if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                delta = 1 if event.key() == Qt.Key.Key_Down else -1
                row = min(max(0, self.results.currentRow() + delta), self.results.count() - 1)
                self.results.setCurrentRow(row)
                return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.activate_current()
                return True
        return super().eventFilter(watched, event)

    def _refresh(self, *_args: object) -> None:
        current = self.results.currentItem()
        previous = current.data(Qt.ItemDataRole.UserRole).key if current else None
        tokens = self.search.text().casefold().split()
        scope = self.categories.currentItem().data(Qt.ItemDataRole.UserRole)
        matches = []
        for entry in self._entries.values():
            if scope == "__pinned__" and entry.key not in self._pins:
                continue
            if scope not in ("", "__pinned__", entry.category):
                continue
            haystack = (
                f"{entry.title} {entry.description} {entry.category} {entry.keywords}".casefold()
            )
            if all(token in haystack for token in tokens):
                matches.append(entry)
        # Search favours title matches; an empty query puts the operator's pins first.
        matches.sort(
            key=lambda entry: (
                not all(token in entry.title.casefold() for token in tokens),
                entry.key not in self._pins,
            )
        )
        self.results.clear()
        selected = 0
        for row, entry in enumerate(matches):
            item = QListWidgetItem(entry.title)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setData(Qt.ItemDataRole.UserRole + 1, entry.key in self._pins)
            item.setToolTip(f"{entry.title}\n{entry.description}")
            self.results.addItem(item)
            if entry.key == previous:
                selected = row
        self.results.setCurrentRow(selected if matches else -1)
        self.empty.setVisible(not matches)
        self.count.setText(f"{len(matches)} {'result' if len(matches) == 1 else 'results'}")
        self._selection_changed()

    def _selection_changed(self, *_args: object) -> None:
        item = self.results.currentItem()
        entry = item.data(Qt.ItemDataRole.UserRole) if item else None
        pinned = entry is not None and entry.key in self._pins
        self.pin_button.setEnabled(entry is not None)
        self.pin_button.setChecked(pinned)
        self.pin_button.setText("Unpin" if pinned else "Pin")
        self.open_button.setEnabled(entry is not None and entry.available())
        self.open_button.setText(entry.button if entry else "Open")

    def _toggle_pin(self) -> None:
        item = self.results.currentItem()
        if item is None:
            return
        key = item.data(Qt.ItemDataRole.UserRole).key
        self._pins.symmetric_difference_update({key})
        self._settings.setValue(_PIN_KEY, json.dumps(sorted(self._pins)))
        self._refresh()

    def activate_current(self) -> None:
        item = self.results.currentItem()
        if item is None:
            return
        entry: NavigationEntry = item.data(Qt.ItemDataRole.UserRole)
        if not entry.available():
            self._selection_changed()
            self.results.viewport().update()
            return
        self.accept()
        entry.activate()
