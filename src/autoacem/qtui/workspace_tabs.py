"""Workspace set — keep-alive stacked workspaces behind bottom Excel-style tabs.

Every workspace's widget tree stays alive in a ``QStackedWidget``, so switching
tabs is a page flip: no serialize/rebuild, no frame reload, no re-render.
The console session is small enough (a handful of workspaces) that no LRU
eviction is needed; it can be added if sessions grow.

Tabs are movable and renamable (double-click opens an in-place line edit;
a context menu offers Rename / Close). The "+" button appends "Workspace N".
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QMenu,
    QStackedWidget,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .panels.image_panel import ImagePanel
from .workspace import DEFAULT_MAX_PANELS, Workspace, WorkspacePanel


class _RenamableTabBar(QTabBar):
    """Bottom tab bar with double-click in-place rename (Excel-style)."""

    rename_finished = Signal(int, str)  # (index, new name)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setShape(QTabBar.Shape.RoundedSouth)
        self.setMovable(True)
        self.setExpanding(False)
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.TextElideMode.ElideRight)
        self.setDrawBase(False)
        self._editor: QLineEdit | None = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        index = self.tabAt(event.position().toPoint())
        if index >= 0:
            self.begin_rename(index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def begin_rename(self, index: int) -> None:
        """Open an editable line edit over the tab; Enter/focus-out commits."""
        if self._editor is not None:
            self._editor.deleteLater()
        editor = QLineEdit(self)
        self._editor = editor
        editor.setGeometry(self.tabRect(index))
        editor.setText(self.tabText(index))
        editor.selectAll()
        committed = False

        def commit() -> None:
            nonlocal committed
            if committed:  # editingFinished can fire for both Enter and focus-out
                return
            committed = True
            text = editor.text().strip()
            if text:
                self.rename_finished.emit(index, text)
            editor.deleteLater()
            if self._editor is editor:
                self._editor = None

        editor.editingFinished.connect(commit)
        editor.show()
        editor.setFocus()


class WorkspaceTabs(QWidget):
    """QStackedWidget of keep-alive Workspaces plus a bottom tab bar."""

    current_changed = Signal(object)  # the now-current Workspace
    workspace_added = Signal(object)  # a newly created Workspace
    engineer_requested = Signal(object)  # WorkspacePanel — atomic engineering on that frame
    claude_requested = Signal(object)  # WorkspacePanel — send what it shows to Claude
    context_menu_requested = Signal(object, object)  # (WorkspacePanel, global QPoint)
    panel_closed = Signal(object)  # WorkspacePanel closed in any workspace

    def __init__(
        self,
        panel_factory: Callable[[], ImagePanel],
        max_panels: int = DEFAULT_MAX_PANELS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._panel_factory = panel_factory
        self.max_panels = max(1, int(max_panels))
        self._dark = False
        self._counter = 0
        self._current: Workspace | None = None

        self._stack = QStackedWidget()

        self._tab_bar = _RenamableTabBar()
        self._tab_bar.currentChanged.connect(self._on_tab_changed)
        self._tab_bar.rename_finished.connect(self.rename_workspace)
        self._tab_bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._tab_bar.customContextMenuRequested.connect(self._on_tab_context_menu)

        self._add_button = QToolButton()
        self._add_button.setText("+")
        self._add_button.setToolTip("New workspace")
        self._add_button.setAutoRaise(True)
        self._add_button.clicked.connect(lambda: self.add_workspace())

        bottom = QHBoxLayout()
        bottom.setContentsMargins(2, 0, 2, 0)
        bottom.setSpacing(2)
        bottom.addWidget(self._tab_bar)
        bottom.addWidget(self._add_button)
        bottom.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._stack, 1)
        layout.addLayout(bottom)

        self.add_workspace()  # a workspace set is never empty

    # ------------------------------------------------------------------ API

    def add_workspace(self, name: str | None = None) -> Workspace:
        """Create, register, and switch to a new workspace."""
        self._counter += 1
        if not name:
            name = f"Workspace {self._counter}"
        workspace = Workspace(
            panel_factory=self._panel_factory, max_panels=self.max_panels
        )
        workspace.set_theme(self._dark)
        workspace.engineer_requested.connect(self.engineer_requested)
        workspace.claude_requested.connect(self.claude_requested)
        workspace.context_menu_requested.connect(self.context_menu_requested)
        workspace.panel_closed.connect(self.panel_closed)
        self._stack.addWidget(workspace)
        # addTab may fire currentChanged before the data is attached; the
        # explicit _on_tab_changed below re-syncs once the data is in place.
        index = self._tab_bar.addTab(name)
        self._tab_bar.setTabData(index, workspace)
        self._tab_bar.setCurrentIndex(index)
        if not self._tab_bar.signalsBlocked():  # during restore() the final sync suffices
            self._on_tab_changed(self._tab_bar.currentIndex())
        self.workspace_added.emit(workspace)
        return workspace

    def set_max_panels(self, value: int) -> None:
        """Change the per-workspace tile cap, existing workspaces included.

        Lowering it below what a workspace already holds never closes a tile —
        that workspace simply reports itself full and the next acquisition
        opens a new tab.
        """
        self.max_panels = max(1, int(value))
        for _name, workspace in self.workspaces():
            workspace.max_panels = self.max_panels

    def allocate_panel(
        self, prefer: Workspace | None = None
    ) -> tuple[Workspace, WorkspacePanel]:
        """A panel for NEW data, overflowing into a fresh workspace when full.

        Tries ``prefer`` (default: the current workspace) first. When that
        workspace is full, a new tab is opened and the panel comes from there:
        **nothing already on screen is ever overwritten to make room**. The
        new tab becomes current, so the operator sees where the data landed.

        Overflow lives here rather than in ``Workspace`` because only the tab
        set can open another workspace; a workspace only knows its own tiles.
        """
        workspace = prefer if prefer is not None else self.current_workspace()
        if workspace is not None:
            panel = workspace.allocate_panel()
            if panel is not None:
                return workspace, panel
        overflow = self.add_workspace()
        panel = overflow.allocate_panel()
        assert panel is not None  # a fresh workspace always has its initial tile
        return overflow, panel

    def close_workspace(self, index: int) -> None:
        """Remove a workspace by tab index; the last one cannot be closed."""
        if self._tab_bar.count() <= 1 or not (0 <= index < self._tab_bar.count()):
            return
        workspace = self._tab_bar.tabData(index)
        self._tab_bar.removeTab(index)
        if isinstance(workspace, Workspace):
            if self._current is workspace:
                self._current = None
            self._stack.removeWidget(workspace)
            workspace.setParent(None)
            workspace.deleteLater()
        self._on_tab_changed(self._tab_bar.currentIndex())

    def rename_workspace(self, index: int, name: str) -> None:
        if 0 <= index < self._tab_bar.count() and name.strip():
            self._tab_bar.setTabText(index, name.strip())

    def current_workspace(self) -> Workspace:
        workspace = self._tab_bar.tabData(self._tab_bar.currentIndex())
        return workspace  # type: ignore[return-value]  # never empty in practice

    def workspaces(self) -> list[tuple[str, Workspace]]:
        """(name, workspace) pairs in tab order."""
        return [
            (self._tab_bar.tabText(i), self._tab_bar.tabData(i))
            for i in range(self._tab_bar.count())
        ]

    def set_current_index(self, index: int) -> None:
        self._tab_bar.setCurrentIndex(index)

    # -------------------------------------------------------- serialization

    def serialize(self) -> dict[str, Any]:
        """The whole set: current tab index plus every workspace's layout."""
        return {
            "current": self._tab_bar.currentIndex(),
            "workspaces": [
                {"name": name, "layout": workspace.serialize()}
                for name, workspace in self.workspaces()
            ],
        }

    def restore(
        self,
        data: dict[str, Any],
        loader: Callable[[dict[str, Any], WorkspacePanel], None],
    ) -> None:
        """Replace the whole set from ``serialize()`` output.

        Raises ``ValueError`` on a structurally empty session *before* touching
        the existing workspaces, so a corrupt file can fall back cleanly.
        """
        entries = data.get("workspaces") if isinstance(data, dict) else None
        if not isinstance(entries, list) or not entries:
            raise ValueError("session data has no workspaces")

        bar = self._tab_bar
        bar.blockSignals(True)
        try:
            while bar.count():
                workspace = bar.tabData(0)
                bar.removeTab(0)
                if isinstance(workspace, Workspace):
                    self._stack.removeWidget(workspace)
                    workspace.setParent(None)
                    workspace.deleteLater()
            self._current = None
            self._counter = 0
            for entry in entries:
                entry = entry if isinstance(entry, dict) else {}
                name = entry.get("name")
                workspace = self.add_workspace(str(name) if name else None)
                layout = entry.get("layout")
                if isinstance(layout, dict):
                    workspace.restore_layout(layout, loader)
            current = data.get("current", 0)
            current = current if isinstance(current, int) else 0
            bar.setCurrentIndex(max(0, min(current, bar.count() - 1)))
        finally:
            bar.blockSignals(False)
        self._on_tab_changed(bar.currentIndex())

    # ------------------------------------------------------------ internals

    def _on_tab_changed(self, index: int) -> None:
        workspace = self._tab_bar.tabData(index) if index >= 0 else None
        if not isinstance(workspace, Workspace):
            return
        self._stack.setCurrentWidget(workspace)
        if workspace is not self._current:
            self._current = workspace
            self.current_changed.emit(workspace)

    def _on_tab_context_menu(self, pos: QPoint) -> None:
        index = self._tab_bar.tabAt(pos)
        if index < 0:
            return
        menu = QMenu(self)
        rename_action = menu.addAction("Rename")
        close_action = menu.addAction("Close")
        close_action.setEnabled(self._tab_bar.count() > 1)
        chosen = menu.exec(self._tab_bar.mapToGlobal(pos))
        if chosen is rename_action:
            self._tab_bar.begin_rename(index)
        elif chosen is close_action:
            self.close_workspace(index)

    # ---------------------------------------------------------------- theme

    def set_theme(self, dark: bool) -> None:
        """Cascade into every workspace; the tab bar itself is styled by the app QSS."""
        self._dark = dark
        for _name, workspace in self.workspaces():
            if isinstance(workspace, Workspace):
                workspace.set_theme(dark)


__all__ = ["WorkspaceTabs"]
