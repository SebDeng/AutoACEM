"""Tools in the console: the sidebar list, the pane column, and each tool's view.

A tool is not a floating window and not part of an acquisition. Its icon on
the activity bar opens the **Tools panel** — the
one place that shows every tool that is running, waiting or failed, plus
the ones on offer — and clicking a tool there splits the work area: the
workspace keeps its tiles on the left and the tool's **pane** opens in a
column beside it. The column sits outside the workspace tabs on purpose: a
tool outlives the acquisitions it serves (the drift tracker keeps jogging
while a workflow holds the scan generator), so its pane must not vanish
when the operator switches workspace. Closing a pane hides the view and
leaves the tool running; only Stop stops it, and the Tools panel and the
status bar keep saying it runs.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from pydantic import ValidationError
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..tools import DriftTracker, Tool, ToolManager, ToolState
from .forms import ParamsForm
from .theme import palette

#: The lamp each state wears, as the console's objectName roles.
_LAMP_ROLE = {
    ToolState.RUNNING: "colOk",
    ToolState.WAITING: "colAttention",
    ToolState.ERROR: "lampFault",
    ToolState.IDLE: "colHeld",
}


def _restyle(label: QLabel, role: str) -> None:
    if label.objectName() != role:
        label.setObjectName(role)
        label.style().unpolish(label)
        label.style().polish(label)


def _lamp(label: QLabel, state: ToolState) -> None:
    label.setText(f"● {state.value}")
    _restyle(label, _LAMP_ROLE[state])


class ToolNotifier(QObject):
    """The manager's changes on the GUI thread.

    The console's manager is threaded, so its listeners are called from the
    tools' worker thread; a widget may only be touched from the GUI thread.
    Emitting from there is safe — the cross-thread connection is queued, as
    ``LiveFrameBridge`` does for frames.
    """

    changed = Signal()

    def __init__(self, manager: ToolManager, parent: QObject | None = None) -> None:
        super().__init__(parent)
        manager.subscribe(self.changed.emit)


# -- the sidebar panel --------------------------------------------------------


class _ToolRow(QFrame):
    """One tool in the Tools panel: lamp, title, status line, and its buttons."""

    def __init__(self, tool: Tool, panel: ToolsPanel) -> None:
        super().__init__()
        self.tool_name = tool.name
        self.setObjectName("toolRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"{tool.title} — click to open its pane beside the workspace")
        self._panel = panel
        layout = QGridLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(1)
        self.title = QLabel(f"<b>{tool.title}</b>")
        self.lamp = QLabel()
        self.status = QLabel()
        self.status.setObjectName("dimLabel")
        self.status.setWordWrap(True)
        self.action = QPushButton()
        self.action.clicked.connect(self._on_action)
        layout.addWidget(self.title, 0, 0)
        layout.addWidget(self.lamp, 0, 1, Qt.AlignmentFlag.AlignRight)
        layout.addWidget(self.status, 1, 0, 1, 2)
        layout.addWidget(self.action, 0, 2, 2, 1, Qt.AlignmentFlag.AlignVCenter)
        layout.setColumnStretch(0, 1)

    def refresh(self, tool: Tool) -> None:
        _lamp(self.lamp, tool.state)
        text = tool.status if tool.status else tool.summary
        self.status.setText(text)
        self.status.setToolTip(text)
        # Available tools open; running ones stop from here, so one list is
        # enough to see AND end everything that is moving the column.
        self.action.setText("Stop" if tool.running else "Open")

    def _on_action(self) -> None:
        if self.action.text() == "Stop":
            self._panel.stop_requested.emit(self.tool_name)
        else:
            self._panel.open_requested.emit(self.tool_name)

    def mousePressEvent(self, event) -> None:  # Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._panel.open_requested.emit(self.tool_name)
        super().mousePressEvent(event)


class ToolsPanel(QWidget):
    """The Tools sidebar panel: what runs now, and what is on offer."""

    #: Open (or bring forward) a tool's pane beside the workspace.
    open_requested = Signal(str)
    stop_requested = Signal(str)

    def __init__(
        self, manager: ToolManager, notifier: ToolNotifier, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self._running_box = QGroupBox("Running")
        running = QVBoxLayout(self._running_box)
        running.setContentsMargins(4, 6, 4, 6)
        self._nothing = QLabel(
            "Nothing is running. A tool keeps working beside the live view, across "
            "the workflows that run meanwhile, until it is stopped here."
        )
        self._nothing.setObjectName("dimLabel")
        self._nothing.setWordWrap(True)
        running.addWidget(self._nothing)
        self._running_layout = running
        layout.addWidget(self._running_box)
        available_box = QGroupBox("Available")
        self._available_box = available_box
        self._available_layout = QVBoxLayout(available_box)
        self._available_layout.setContentsMargins(4, 6, 4, 6)
        layout.addWidget(available_box)
        layout.addStretch(1)
        self._running_rows: dict[str, _ToolRow] = {}
        self._available_rows: dict[str, _ToolRow] = {}
        for tool in manager.tools():
            row = _ToolRow(tool, self)
            self._available_rows[tool.name] = row
            self._available_layout.addWidget(row)
        notifier.changed.connect(self.refresh)
        self.refresh()

    def running_names(self) -> list[str]:
        return list(self._running_rows)

    def refresh(self) -> None:
        # A failed tool stays in "Running" until it is started again: its
        # reason must be seen, and this is where the operator looks.
        shown = [t for t in self._manager.tools() if t.running or t.state is ToolState.ERROR]
        names = {t.name for t in shown}
        for name in [n for n in self._running_rows if n not in names]:
            self._running_rows.pop(name).deleteLater()
        for tool in shown:
            row = self._running_rows.get(tool.name)
            if row is None:
                row = _ToolRow(tool, self)
                self._running_rows[tool.name] = row
                self._running_layout.addWidget(row)
            row.refresh(tool)
        self._nothing.setVisible(not shown)
        for tool in self._manager.tools():
            row = self._available_rows[tool.name]
            row.refresh(tool)
            row.setVisible(tool.name not in names)
        self._available_box.setVisible(any(t.name not in names for t in self._manager.tools()))

    def set_theme(self, dark: bool) -> None:
        pass  # stylesheet-driven


# -- the pane column ------------------------------------------------------------


class ToolPane(QFrame):
    """One tool's view under a chrome bar; ✕ hides the view, never the tool."""

    hide_requested = Signal(str)

    def __init__(self, tool: Tool, view: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tool_name = tool.name
        self.view = view
        self.setObjectName("toolPane")
        bar = QWidget()
        bar.setObjectName("workspaceTitleBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar.setFixedHeight(26)
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(6, 0, 2, 0)
        caption = QLabel(f"Tool · {tool.title}")
        caption.setObjectName("dimLabel")
        self.lamp = QLabel()
        close = QToolButton()
        close.setText("✕")
        close.setAutoRaise(True)
        close.setToolTip("Hide this pane; the tool keeps running (stop it with Stop)")
        close.clicked.connect(lambda: self.hide_requested.emit(self.tool_name))
        bar_layout.addWidget(caption, 1)
        bar_layout.addWidget(self.lamp)
        bar_layout.addWidget(close)
        scroll = QScrollArea()
        scroll.setObjectName("toolScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # The view wraps to the pane's width; it never scrolls sideways.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(view)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addWidget(scroll, 1)

    def refresh(self, tool: Tool) -> None:
        _lamp(self.lamp, tool.state)


class ToolColumn(QSplitter):
    """Tool panes, stacked, in the column the work area splits off for them."""

    def __init__(
        self, manager: ToolManager, notifier: ToolNotifier, parent: QWidget | None = None
    ) -> None:
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setObjectName("toolColumn")
        self.setChildrenCollapsible(False)
        self.setMinimumWidth(340)
        self._manager = manager
        self._panes: dict[str, ToolPane] = {}
        self._dark = False
        notifier.changed.connect(self.refresh)
        self.hide()

    def pane(self, name: str) -> ToolPane | None:
        return self._panes.get(name)

    def open(self, name: str) -> ToolPane:
        """Show ``name``'s pane, building it the first time; the column shows with it."""
        pane = self._panes.get(name)
        if pane is None:
            tool = self._manager.tool(name)
            pane = ToolPane(tool, make_view(tool, self._manager, dark=self._dark))
            pane.hide_requested.connect(self.close_pane)
            self._panes[name] = pane
            self.addWidget(pane)
        pane.show()
        self.show()
        self.refresh()
        return pane

    def close_pane(self, name: str) -> None:
        pane = self._panes.get(name)
        if pane is not None:
            pane.hide()
        if not any(p.isVisibleTo(self) for p in self._panes.values()):
            self.hide()

    def open_names(self) -> list[str]:
        return [name for name, pane in self._panes.items() if pane.isVisibleTo(self)]

    def refresh(self) -> None:
        for name, pane in self._panes.items():
            if not pane.isVisibleTo(self):
                continue
            tool = self._manager.tool(name)
            pane.refresh(tool)
            refresh = getattr(pane.view, "refresh", None)
            if refresh is not None:
                refresh()

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        for pane in self._panes.values():
            set_theme = getattr(pane.view, "set_theme", None)
            if set_theme is not None:
                set_theme(dark)


# -- the drift tracker's view -----------------------------------------------------


class DriftTrackerView(QWidget):
    """Start/stop, what the loop believes, its history, and its parameters."""

    def __init__(self, tool: DriftTracker, manager: ToolManager, *, dark: bool = False) -> None:
        super().__init__()
        self._tool = tool
        self._manager = manager
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        intro = QLabel(
            "Start, and the correction runs by itself: a few live frames measure the drift "
            "with the stage still, then the piezo stage moves the sample at the drift's own "
            "velocity so the field stays put, re-measured from every live frame. Nothing "
            "else to press — acquire as usual; it keeps correcting underneath, across "
            "workflows (unmeasured while one holds the scan), until Stop."
        )
        intro.setWordWrap(True)
        intro.setObjectName("dimLabel")
        layout.addWidget(intro)

        controls = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._on_start_stop)
        self.lamp = QLabel()
        controls.addWidget(self.start_button)
        controls.addWidget(self.lamp)
        controls.addStretch(1)
        layout.addLayout(controls)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.error = QLabel()
        self.error.setObjectName("errorLabel")
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        self._readouts: dict[str, QLabel] = {}
        for row, (key, label) in enumerate(
            (
                ("jog", "Correction: piezo velocity (stage axes)"),
                ("drift", "Drift measured (image axes)"),
                ("error", "Residual: field off by"),
                ("limit", "Follows up to (this field, frame rate)"),
                ("axes", "Correction direction"),
                ("frames", "Live frames used · seen"),
            )
        ):
            name = QLabel(label)
            name.setObjectName("dimLabel")
            value = QLabel("—")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(name, row, 0)
            grid.addWidget(value, row, 1)
            self._readouts[key] = value
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)

        self._plots: list[pg.PlotWidget] = []
        self._error_plot = self._plot("residual: field off by (pm)")
        self._drift_plot = self._plot("drift estimate (pm/s)")
        self._curves = {
            "ex": self._error_plot.plot([], [], pen=pg.mkPen("#d9534f", width=2), name="x"),
            "ey": self._error_plot.plot([], [], pen=pg.mkPen("#2a82da", width=2), name="y"),
            "vx": self._drift_plot.plot([], [], pen=pg.mkPen("#d9534f", width=2), name="x"),
            "vy": self._drift_plot.plot([], [], pen=pg.mkPen("#2a82da", width=2), name="y"),
        }
        layout.addWidget(self._error_plot)
        layout.addWidget(self._drift_plot)

        params_box = QGroupBox("Parameters (applied at Start)")
        params_layout = QVBoxLayout(params_box)
        self.form = ParamsForm(type(tool.params).model_json_schema())
        self.form.set_values(tool.params.model_dump())
        params_layout.addWidget(self.form)
        layout.addWidget(params_box)
        layout.addStretch(1)
        self.set_theme(dark)
        self.refresh()

    def _plot(self, title: str) -> pg.PlotWidget:
        plot = pg.PlotWidget(title=title)
        plot.setMinimumHeight(140)
        plot.showGrid(x=True, y=True, alpha=0.15)
        plot.setLabel("bottom", "s")
        for edge in ("bottom", "left"):
            plot.getAxis(edge).enableAutoSIPrefix(False)
        plot.addLegend(offset=(-8, 8))  # top right, off the settling transient
        self._plots.append(plot)
        return plot

    def _on_start_stop(self) -> None:
        name = self._tool.name
        if self._tool.running:
            self._manager.stop(name)
            return
        try:
            self._tool.configure(self.form.values())
        except ValidationError as exc:
            self.error.setText(f"parameters refused: {exc.errors()[0].get('msg', exc)}")
            self.error.show()
            return
        self.error.hide()
        self._manager.start(name)

    def refresh(self) -> None:
        tool = self._tool
        _lamp(self.lamp, tool.state)
        self.start_button.setText("Stop" if tool.running else "Start")
        self.form.setEnabled(not tool.running)
        self.status.setText(tool.status or tool.summary)
        _restyle(self.status, "errorLabel" if tool.state is ToolState.ERROR else "")
        running_or_ran = tool.frames > 0
        d, e, j = tool.drift * 1e12, tool.error * 1e12, tool.jog * 1e12
        values = {
            "drift": f"({d[0]:+.1f}, {d[1]:+.1f}) pm/s" if running_or_ran else "—",
            "error": f"{np.hypot(*e):.1f} pm  ({e[0]:+.1f}, {e[1]:+.1f})"
            if running_or_ran
            else "—",
            "jog": f"({j[0]:+.1f}, {j[1]:+.1f}) pm/s",
            "limit": "—"
            if tool.speed_limit_m_per_s is None
            else f"{tool.speed_limit_m_per_s * 1e12:.0f} pm/s",
            "axes": {
                None: "not checked yet",
                True: "checked: it holds",
                False: "WRONG: moved the field away",
            }[tool.axes_verified],
            "frames": self._frames_text(),
        }
        for key, text in values.items():
            self._readouts[key].setText(text)
        if tool.history:
            h = np.array(tool.history)
            t = h[:, 0] - h[0, 0]
            self._curves["ex"].setData(t, h[:, 1] * 1e12)
            self._curves["ey"].setData(t, h[:, 2] * 1e12)
            self._curves["vx"].setData(t, h[:, 3] * 1e12)
            self._curves["vy"].setData(t, h[:, 4] * 1e12)
        else:
            for curve in self._curves.values():
                curve.setData([], [])

    def _frames_text(self) -> str:
        tool, manager = self._tool, self._manager
        text = f"{tool.seen} of {manager.received}"
        if tool.frame_interval_s is not None:
            text += f" · one every {tool.frame_interval_s:.1f} s"
        if manager.received and manager.dropped * 2 > manager.received:
            text += " — processing is slower than the live view"
        return text

    def set_theme(self, dark: bool) -> None:
        colors = palette(dark)
        for plot in self._plots:
            plot.setBackground(colors.viewport)


def make_view(tool: Tool, manager: ToolManager, *, dark: bool = False) -> QWidget:
    """The pane body for ``tool``: its own view, or a status line for a tool without one."""
    if isinstance(tool, DriftTracker):
        return DriftTrackerView(tool, manager, dark=dark)
    fallback = QLabel(tool.summary)
    fallback.setWordWrap(True)
    return fallback


__all__ = [
    "DriftTrackerView",
    "ToolColumn",
    "ToolNotifier",
    "ToolPane",
    "ToolsPanel",
    "make_view",
]
