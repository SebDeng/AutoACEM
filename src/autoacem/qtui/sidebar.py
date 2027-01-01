"""The activity bar and the one sidebar panel it shows.

The things the operator *acts on* (Run, Results, Positions, Compute, Atomic
engineering, and Tools, DESIGN §3.25) are icons on a 48 px bar and one panel
shown at a time: clicking an icon shows its panel, clicking the active icon
again folds the sidebar away. A new feature is a new icon, not a new dock.
⌘K's "Show …" commands and the menus reach the same panels through
:meth:`Sidebar.show_panel`.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QToolBar, QVBoxLayout, QWidget

_ICON_PX = 22

#: Inline stroke icons, tinted at render time so they follow the theme.
ICONS: dict[str, str] = {
    "run": '<polygon points="6 4 20 12 6 20 6 4"/>',
    "results": '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/>'
    '<rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>',
    "positions": '<path d="M12 22s7-7 7-12a7 7 0 0 0-14 0c0 5 7 12 7 12z"/><circle cx="12" cy="10" r="2.5"/>',
    "compute": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
    '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3"/>',
    "engineering": '<circle cx="12" cy="12" r="2"/><ellipse cx="12" cy="12" rx="10" ry="4"/>'
    '<ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(60 12 12)"/>'
    '<ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(120 12 12)"/>',
    "tools": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1'
    '-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>',
}


def make_icon(paths: str, color: str, *, px: int = _ICON_PX) -> QIcon:
    """A stroke icon from SVG path markup, in one colour; empty when SVG is unavailable."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f"{paths}</svg>"
    )
    try:
        from PySide6.QtSvg import QSvgRenderer
    except ImportError:  # pragma: no cover — PySide6 ships QtSvg; a stripped build shows text
        return QIcon()
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return QIcon(pixmap)


class Sidebar(QWidget):
    """One panel at a time, by name.

    Not a ``QStackedWidget``: a stack's minimum size is the largest of all
    its pages, and the Run form alone would have set the window's minimum
    height past a laptop screen. Hidden widgets do not count in a layout,
    so the panels share one layout and only the current one is shown.
    """

    current_changed = Signal(str)  # the shown panel's name, "" when none

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._names: list[str] = []
        self._titles: dict[str, str] = {}
        self._widgets: dict[str, QWidget] = {}
        self._current: str | None = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

    def add(self, name: str, title: str, widget: QWidget) -> None:
        if name in self._names:
            raise ValueError(f"sidebar already has a panel named {name!r}")
        self._names.append(name)
        self._titles[name] = title
        self._widgets[name] = widget
        self._layout.addWidget(widget)
        if self._current is None:
            self._current = name
            widget.setVisible(True)
        else:
            widget.setVisible(False)

    def names(self) -> list[str]:
        return list(self._names)

    def title(self, name: str) -> str:
        return self._titles[name]

    def widget(self, name: str) -> QWidget:
        return self._widgets[name]

    def current(self) -> str | None:
        return self._current

    def show_panel(self, name: str) -> None:
        if name not in self._names:
            raise ValueError(f"no sidebar panel named {name!r}; have {self._names}")
        if self._current == name:
            return
        # Hide first, show last. In registration order the new panel can
        # appear while the old one is still up, and for that moment the dock
        # asks for BOTH minimum heights. Atomic engineering (942 px) plus Run
        # grows a maximized laptop window past the screen, and a window never
        # shrinks back, which puts Run and Stop below the bottom edge.
        for key, widget in self._widgets.items():
            if key != name:
                widget.setVisible(False)
        self._widgets[name].setVisible(True)
        self._current = name
        self.current_changed.emit(name)


class ActivityBar(QToolBar):
    """The 48 px strip of icons; exclusive, and optional (click again to fold)."""

    panel_requested = Signal(str)  # name, or "" to fold the sidebar

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Panels", parent)
        self.setObjectName("activityBar")
        self.setMovable(False)
        self.setFloatable(False)
        self.setOrientation(Qt.Orientation.Vertical)
        self.setIconSize(QSize(_ICON_PX, _ICON_PX))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setFixedWidth(48)
        self._group = QActionGroup(self)
        self._group.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)
        self._actions: dict[str, QAction] = {}
        self._paths: dict[str, str] = {}
        self._color = "#555555"

    def add(self, name: str, title: str, paths: str, *, tooltip: str = "") -> QAction:
        action = QAction(title, self)
        action.setCheckable(True)
        action.setToolTip(tooltip or title)
        action.setIcon(make_icon(paths, self._color))
        action.setData(name)
        action.triggered.connect(lambda checked, n=name: self.panel_requested.emit(n if checked else ""))
        self._group.addAction(action)
        self.addAction(action)
        self._actions[name] = action
        self._paths[name] = paths
        return action

    def action(self, name: str) -> QAction:
        return self._actions[name]

    def names(self) -> list[str]:
        return list(self._actions)

    def active(self) -> str | None:
        for key, action in self._actions.items():
            if action.isChecked():
                return key
        return None

    def set_active(self, name: str | None) -> None:
        """Reflect the sidebar's state without emitting a request.

        ``setChecked`` emits ``toggled``, never ``triggered`` — and only
        ``triggered`` asks for a panel — so nothing here talks back.
        """
        for key, action in self._actions.items():
            action.setChecked(key == name)

    def set_theme(self, dark: bool) -> None:
        self._color = "#cfcfcf" if dark else "#444444"
        for name, action in self._actions.items():
            action.setIcon(make_icon(self._paths[name], self._color))


__all__ = ["ICONS", "ActivityBar", "Sidebar", "make_icon"]
