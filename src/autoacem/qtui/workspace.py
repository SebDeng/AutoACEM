"""Free-tiling workspace — recursive splitter tree of chromed image panels.

Tiling in the manner of Nion Swift and DigitalMicrograph. A workspace
holds one root item — a single panel or a nested ``QSplitter`` tree — and
every panel can be split horizontally/vertically or closed from its own
title-bar chrome. Splitting replaces the panel with a two-child splitter
(50/50); closing promotes the lone sibling back out of its splitter, so the
tree never accumulates degenerate single-child splitters.

Panels also re-tile by drag: grabbing a title bar lifts the panel, edge bands
of the hovered panel split it, and the middle swaps the two. Because every
arrangement is a splitter tree, the outcome is gapless by construction — the
"magnetic" feel needs no snapping arithmetic and nothing ever floats free.
Drags reparent widgets, never rebuild them, so a moved panel keeps its image,
colormap and frame index (see ``workspace_drag`` for the geometry and
overlay).

Auto-allocation never overwrites a tile that is showing data. A workspace
that is out of room says so (``allocate_panel`` returns ``None``) and lets
``WorkspaceTabs`` open another workspace; recycling the least-recently-shown
tile would silently destroy data the operator is still reading.

The workspace does not know where frames come from: the console injects a
``panel_factory`` producing wired ``ImagePanel``s, and session restore calls
a caller-supplied ``loader(state, panel)`` per panel.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..instrument.types import Frame
from .panels.image_panel import COLORMAPS, ImagePanel
from .panels.metadata_panel import MetadataPanel
from .theme import palette
from .workspace_drag import (
    DRAG_THRESHOLD_PX,
    DragOverlay,
    DropZone,
    drop_zone_for,
    indicator_rect,
)

_TITLE_BAR_HEIGHT = 26

# How many tiles one workspace will grow to before auto-allocation reports it
# is full. Chosen for legibility, not capacity: past this, tiles stop being
# readable at console size. Overflow is the caller's policy — WorkspaceTabs
# opens a fresh workspace rather than letting anything be overwritten.
DEFAULT_MAX_PANELS = 8


class _TitleBar(QWidget):
    """The panel's drag handle, and the reason drag detection lives in a subclass.

    An event filter on a plain ``QWidget`` is not enough: Qt hit-tests the
    press against the *topmost child*, and the caption label spans nearly the
    whole bar, so the label became the implicit mouse grabber and every
    subsequent move went to it. The caption is therefore mouse-transparent
    (see ``WorkspacePanel``) and this widget accepts the press itself, which
    is what keeps the grab — and the rest of the drag — here.
    """

    pressed = Signal()  # a plain press: the panel should take selection
    drag_started = Signal(QPoint)  # global pos, once past the threshold
    drag_moved = Signal(QPoint)  # global pos
    drag_finished = Signal(QPoint)  # global pos

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._press_global: QPoint | None = None
        self._dragging = False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self._press_global = event.globalPosition().toPoint()
        self._dragging = False
        self.pressed.emit()
        event.accept()  # keep the implicit grab: without this there is no drag

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._press_global is None:
            super().mouseMoveEvent(event)
            return
        current = event.globalPosition().toPoint()
        if not self._dragging:
            delta = current - self._press_global
            if max(abs(delta.x()), abs(delta.y())) < DRAG_THRESHOLD_PX:
                event.accept()
                return
            self._dragging = True
            self.drag_started.emit(current)
        self.drag_moved.emit(current)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        if self._dragging:
            self.drag_finished.emit(event.globalPosition().toPoint())
        self._press_global = None
        self._dragging = False
        event.accept()


class WorkspacePanel(QWidget):
    """One tile: a 26 px chrome bar (caption + split/close buttons) over an ImagePanel."""

    activated = Signal(object)  # self — clicked anywhere, requests selection
    split_requested = Signal(object, Qt.Orientation)  # (self, splitter orientation)
    close_requested = Signal(object)  # self
    engineer_requested = Signal(object)  # self — "atomic engineering on this frame"
    claude_requested = Signal(object)  # self — "send what this window shows to Claude"
    #: A right-click on the window: (self, global QPoint). The console builds the
    #: menu from the verb registry; the panel only says where it was asked.
    context_menu_requested = Signal(object, object)
    # Title-bar drag, in global coordinates; the workspace owns the retiling.
    drag_started = Signal(object, QPoint)  # (self, global pos)
    drag_moved = Signal(QPoint)  # global pos
    drag_finished = Signal(QPoint)  # global pos

    def __init__(self, image_panel: ImagePanel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image_panel = image_panel
        self.shown_key: str | None = None
        self._dark = False

        # -- title bar --------------------------------------------------------
        self._title_bar = _TitleBar()
        self._title_bar.setObjectName("workspaceTitleBar")
        self._title_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._title_bar.setFixedHeight(_TITLE_BAR_HEIGHT)
        bar_layout = QHBoxLayout(self._title_bar)
        bar_layout.setContentsMargins(6, 0, 2, 0)
        bar_layout.setSpacing(2)

        self._caption = QLabel("")
        self._caption.setObjectName("dimLabel")
        # The caption spans nearly the whole bar. Left hit-testable it would
        # swallow the press that starts a drag (and become the mouse grabber),
        # so presses fall through to the bar itself.
        self._caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        bar_layout.addWidget(self._caption, 1)

        # Metadata is a property of the frame, so it lives on the frame: a
        # translucent inspector in the window's corner, toggled by ⓘ, instead
        # of a dock that showed one window's metadata at a time.
        self._info_button = self._chrome_button("ⓘ", "Show this frame's metadata")
        self._info_button.setCheckable(True)
        self._info_button.toggled.connect(self.set_metadata_visible)
        self._engineer_button = self._chrome_button("⚛", "Atomic engineering on this frame")
        self._engineer_button.clicked.connect(lambda: self.engineer_requested.emit(self))
        # One click hands Claude what this window shows (DESIGN §3.26).
        self._claude_button = self._chrome_button("✻", "Send what this window shows to Claude")
        self._claude_button.clicked.connect(lambda: self.claude_requested.emit(self))
        self._split_h_button = self._chrome_button("⊟", "Split horizontally")
        self._split_h_button.clicked.connect(
            lambda: self.split_requested.emit(self, Qt.Orientation.Horizontal)
        )
        self._split_v_button = self._chrome_button("⊞", "Split vertically")
        self._split_v_button.clicked.connect(
            lambda: self.split_requested.emit(self, Qt.Orientation.Vertical)
        )
        self._close_button = self._chrome_button("✕", "Close panel")
        self._close_button.clicked.connect(lambda: self.close_requested.emit(self))
        for button in (
            self._info_button,
            self._engineer_button,
            self._claude_button,
            self._split_h_button,
            self._split_v_button,
            self._close_button,
        ):
            bar_layout.addWidget(button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._title_bar)
        layout.addWidget(self.image_panel, 1)

        self._metadata_overlay = QFrame(self.image_panel)
        self._metadata_overlay.setObjectName("metadataOverlay")
        self._metadata_overlay.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        overlay_layout = QVBoxLayout(self._metadata_overlay)
        overlay_layout.setContentsMargins(4, 4, 4, 4)
        self.metadata_view = MetadataPanel()
        overlay_layout.addWidget(self.metadata_view)
        self._metadata_overlay.hide()
        # Kept current whether or not it is shown: the ⓘ shows what is there.
        self.image_panel.frame_changed.connect(
            lambda _index, metadata: self.metadata_view.show_metadata(metadata)
        )

        # Content clicks select too (the DigitalMicrograph convention).
        self.image_panel.selected_clicked.connect(lambda: self.activated.emit(self))

        # The title bar is the drag handle; the chrome buttons are its own
        # children and keep their own presses.
        self._title_bar.pressed.connect(lambda: self.activated.emit(self))
        self._title_bar.drag_started.connect(
            lambda pos: self.drag_started.emit(self, pos)
        )
        self._title_bar.drag_moved.connect(self.drag_moved)
        self._title_bar.drag_finished.connect(self.drag_finished)

        self.set_theme(self._dark)

    # -------------------------------------------------------------- metadata

    def set_metadata_visible(self, visible: bool) -> None:
        """Show the frame's metadata over the image's top-right corner."""
        if visible:
            self.metadata_view.show_metadata(self.image_panel.current_metadata)
            self._place_metadata_overlay()
            self._metadata_overlay.show()
            self._metadata_overlay.raise_()
        else:
            self._metadata_overlay.hide()
        if self._info_button.isChecked() != visible:
            self._info_button.setChecked(visible)

    def metadata_visible(self) -> bool:
        return self._metadata_overlay.isVisibleTo(self)

    def _place_metadata_overlay(self) -> None:
        host = self.image_panel
        width = min(300, max(180, host.width() - 16))
        height = min(int(host.height() * 0.45), 300)
        self._metadata_overlay.setGeometry(host.width() - width - 8, 8, width, max(height, 80))

    def resizeEvent(self, event) -> None:  # Qt override
        super().resizeEvent(event)
        if self._metadata_overlay.isVisible():
            self._place_metadata_overlay()

    @staticmethod
    def _chrome_button(text: str, tooltip: str) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.setAutoRaise(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return button

    # -------------------------------------------------------------- content

    def show_key_frames(self, key: str, frames: Sequence[Frame], index: int = 0) -> None:
        """Display a DataStore key's frames and take its name as caption.

        The key is adopted BEFORE the frames are handed over: ``set_frames``
        emits ``frame_changed`` synchronously, and a listener that asks this
        window what it is showing (the engineering overlay does, to decide
        what the frame wears) must not be told the previous key, or None.
        """
        self.shown_key = key
        self.set_caption(key)
        self.image_panel.set_frames(frames, index)

    def set_caption(self, text: str) -> None:
        self._caption.setText(text)

    # ---------------------------------------------------------------- state

    def state(self) -> dict[str, Any]:
        """Serializable per-panel state (what is shown and how)."""
        return {
            "title": self._caption.text(),
            "key": self.shown_key,
            "frame_index": self.image_panel.current_index,
            "colormap": self.image_panel.colormap_name,
            "autoscale": self.image_panel.autoscale,
            "metadata": self.metadata_visible(),
        }

    def apply_display_state(self, state: dict[str, Any]) -> None:
        """Restore colormap/autoscale from a ``state()`` dict; ignores unknowns."""
        colormap = state.get("colormap")
        autoscale = state.get("autoscale")
        kwargs: dict[str, Any] = {}
        if isinstance(colormap, str) and colormap in COLORMAPS:
            kwargs["colormap"] = colormap
        if autoscale is not None:
            kwargs["autoscale"] = bool(autoscale)
        if kwargs:
            self.image_panel.set_display(**kwargs)
        if state.get("metadata"):
            self.set_metadata_visible(True)

    # ------------------------------------------------------------ selection

    def mousePressEvent(self, event: QMouseEvent) -> None:
        # Title-bar (and any other non-consumed) clicks request selection.
        self.activated.emit(self)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event) -> None:  # Qt override
        self.context_menu_requested.emit(self, event.globalPos())

    # ----------------------------------------------------------------- drag

    def set_lifted(self, lifted: bool) -> None:
        """Mark this tile as the one being dragged (its slot reads as vacated)."""
        p = palette(self._dark)
        if lifted:
            self._title_bar.setStyleSheet(
                f"#workspaceTitleBar {{ background: {p.panel_2};"
                f" border: 1px dashed {p.accent}; }}"
                f" QLabel {{ color: {p.accent}; background: transparent; }}"
                f" QToolButton {{ border: none; background: transparent;"
                f" color: {p.dim}; padding: 0px 4px; }}"
            )
        else:
            self.set_theme(self._dark)

    # ---------------------------------------------------------------- theme

    def set_theme(self, dark: bool) -> None:
        """Style the chrome from the theme palette and cascade to the viewport."""
        self._dark = dark
        p = palette(dark)
        self._title_bar.setStyleSheet(
            f"#workspaceTitleBar {{ background: {p.panel_2};"
            f" border-bottom: 1px solid {p.line}; }}"
            f" QLabel {{ color: {p.dim}; background: transparent; }}"
            f" QToolButton {{ border: none; background: transparent;"
            f" color: {p.dim}; padding: 0px 4px; }}"
            f" QToolButton:hover {{ color: {p.text}; }}"
        )
        self.image_panel.set_theme(dark)


class Workspace(QWidget):
    """One free-tiling layout: a root panel or nested QSplitter tree."""

    selection_changed = Signal(object)  # newly selected WorkspacePanel
    panel_added = Signal(object)  # WorkspacePanel
    panel_closed = Signal(object)  # WorkspacePanel, detached and about to be destroyed
    layout_changed = Signal()
    engineer_requested = Signal(object)  # WorkspacePanel — atomic engineering on that frame
    claude_requested = Signal(object)  # WorkspacePanel — send what it shows to Claude
    context_menu_requested = Signal(object, object)  # (WorkspacePanel, global QPoint)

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
        self._selected_panel: WorkspacePanel | None = None

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        initial = self._create_panel()
        self._root: QWidget = initial
        self._layout.addWidget(initial)
        self.select(initial)
        self.panel_added.emit(initial)

        # Drag-to-retile state. The overlay sits above the tree, mouse
        # transparent, and is driven entirely from the handlers below.
        self._overlay = DragOverlay(self)
        self._overlay.setGeometry(self.rect())
        self._drag_panel: WorkspacePanel | None = None
        self._drag_target: WorkspacePanel | None = None
        self._drag_zone: DropZone | None = None

    # ------------------------------------------------------------- creation

    def _create_panel(self) -> WorkspacePanel:
        panel = WorkspacePanel(self._panel_factory())
        panel.activated.connect(self.select)
        panel.split_requested.connect(self.split_panel)
        panel.close_requested.connect(self.close_panel)
        panel.engineer_requested.connect(self.engineer_requested)
        panel.claude_requested.connect(self.claude_requested)
        panel.context_menu_requested.connect(self.context_menu_requested)
        panel.drag_started.connect(self._on_drag_started)
        panel.drag_moved.connect(self._on_drag_moved)
        panel.drag_finished.connect(self._on_drag_finished)
        panel.set_theme(self._dark)
        return panel

    # ------------------------------------------------------------- tree ops

    def panels(self) -> list[WorkspacePanel]:
        """All panels in tree (visual) order."""
        found: list[WorkspacePanel] = []

        def walk(widget: QWidget) -> None:
            if isinstance(widget, WorkspacePanel):
                found.append(widget)
            elif isinstance(widget, QSplitter):
                for i in range(widget.count()):
                    walk(widget.widget(i))

        walk(self._root)
        return found

    # ------------------------------------------------------------- allocation

    def empty_panels(self) -> list[WorkspacePanel]:
        """Panels not currently showing a DataStore key, in tree order."""
        return [panel for panel in self.panels() if panel.shown_key is None]

    def largest_panel(self) -> WorkspacePanel:
        """The biggest panel by viewport area; ties go to the first in tree order."""
        return max(self.panels(), key=lambda panel: panel.width() * panel.height())

    def _cap(self, max_panels: int | None) -> int:
        return self.max_panels if max_panels is None else max(1, int(max_panels))

    def is_full(self, max_panels: int | None = None) -> bool:
        """True when :meth:`allocate_panel` would have nowhere to put new data."""
        return not self.empty_panels() and len(self.panels()) >= self._cap(max_panels)

    def allocate_panel(self, max_panels: int | None = None) -> WorkspacePanel | None:
        """Find or create a panel for NEW data, or ``None`` if this workspace is full.

        Preference order: the selected panel if it is empty; the first other
        empty panel; below the cap, a fresh tile split off the largest panel
        along its longer side.

        **At the cap the answer is ``None``.** Nothing is ever recycled:
        reusing the least-recently-updated tile would silently destroy data
        the operator is still looking at, with no warning and no undo. Deciding where the overflow goes belongs to the
        caller — ``WorkspaceTabs`` opens a fresh workspace instead. The
        returned panel is never auto-selected here.
        """
        selected = self._selected_panel
        if selected is not None and selected.shown_key is None:
            return selected
        empties = self.empty_panels()
        if empties:
            return empties[0]
        if len(self.panels()) >= self._cap(max_panels):
            return None
        target = self.largest_panel()
        orientation = (
            Qt.Orientation.Horizontal
            if target.width() > target.height()
            else Qt.Orientation.Vertical
        )
        new_panel = self.split_panel(target, orientation)
        if selected is not None:
            self.select(selected)  # split_panel selected the new tile; undo that
        return new_panel

    def _insert_beside(
        self,
        target: QWidget,
        incoming: QWidget,
        orientation: Qt.Orientation,
        *,
        before: bool,
    ) -> QSplitter:
        """Replace ``target`` with a splitter holding target and incoming, 50/50.

        ``before`` puts ``incoming`` on the left/top side. Shared by splitting
        (incoming is a fresh panel) and by drag-to-retile (incoming is an
        existing panel just detached from elsewhere).
        """
        splitter = QSplitter(orientation)
        splitter.setChildrenCollapsible(False)

        parent = target.parentWidget()
        if isinstance(parent, QSplitter):
            index = parent.indexOf(target)
            sizes = parent.sizes()
            splitter.addWidget(target)  # reparents out of the old splitter
            if before:
                splitter.insertWidget(0, incoming)
            else:
                splitter.addWidget(incoming)
            parent.insertWidget(index, splitter)
            parent.setSizes(sizes)  # the split must not shift its siblings
        else:  # target is the root item
            self._layout.removeWidget(target)
            splitter.addWidget(target)
            if before:
                splitter.insertWidget(0, incoming)
            else:
                splitter.addWidget(incoming)
            self._layout.addWidget(splitter)
            self._root = splitter

        total = (
            splitter.width()
            if orientation == Qt.Orientation.Horizontal
            else splitter.height()
        )
        half = max(1, total // 2)  # equal shares even before the first show
        splitter.setSizes([half, half])
        return splitter

    def _detach_panel(self, panel: WorkspacePanel) -> None:
        """Unhook ``panel`` from the tree, promoting a lone sibling. Keeps it alive.

        The inverse of :meth:`_insert_beside`, and the reason a dragged panel
        keeps its image, colormap and frame index: the widget is reparented,
        never rebuilt.
        """
        parent = panel.parentWidget()
        panel.setParent(None)

        # Promote a lone sibling out of its now-degenerate splitter.
        if isinstance(parent, QSplitter) and parent.count() == 1:
            lone = parent.widget(0)
            grand = parent.parentWidget()
            if isinstance(grand, QSplitter):
                index = grand.indexOf(parent)
                sizes = grand.sizes()
                parent.setParent(None)
                grand.insertWidget(index, lone)
                grand.setSizes(sizes)
            else:  # the splitter was the root
                self._layout.removeWidget(parent)
                parent.setParent(None)
                self._layout.addWidget(lone)
                self._root = lone
            parent.deleteLater()

    def split_panel(
        self, panel: WorkspacePanel, orientation: Qt.Orientation
    ) -> WorkspacePanel:
        """Replace ``panel`` with a splitter holding it and a new panel, 50/50."""
        new_panel = self._create_panel()
        self._insert_beside(panel, new_panel, orientation, before=False)
        self.select(new_panel)
        self.panel_added.emit(new_panel)
        self.layout_changed.emit()
        return new_panel

    # -------------------------------------------------------- drag retiling

    def panel_rect(self, panel: WorkspacePanel) -> QRect:
        """``panel``'s geometry in workspace-local coordinates."""
        return QRect(panel.mapTo(self, QPoint(0, 0)), panel.size())

    def panel_at(self, pos: QPoint) -> WorkspacePanel | None:
        """The panel containing ``pos`` (workspace-local coordinates)."""
        for panel in self.panels():
            if self.panel_rect(panel).contains(pos):
                return panel
        return None

    def move_panel(
        self, panel: WorkspacePanel, target: WorkspacePanel, zone: DropZone
    ) -> None:
        """Re-tile ``panel`` onto ``target``'s ``zone``.

        An edge zone detaches the panel and re-inserts it as target's sibling
        on that side; CENTER exchanges the two panels in place. Either way the
        splitter tree stays gapless, which is what makes the drop read as
        magnetic without any snapping arithmetic.
        """
        panels = self.panels()
        if panel is target or panel not in panels or target not in panels:
            return
        if zone is DropZone.CENTER:
            self._swap_panels(panel, target)
        else:
            orientation = (
                Qt.Orientation.Horizontal
                if zone in (DropZone.LEFT, DropZone.RIGHT)
                else Qt.Orientation.Vertical
            )
            self._detach_panel(panel)
            self._insert_beside(
                target,
                panel,
                orientation,
                before=zone in (DropZone.LEFT, DropZone.TOP),
            )
        self.layout_changed.emit()

    def _swap_panels(self, first: WorkspacePanel, second: WorkspacePanel) -> None:
        """Exchange two panels' slots, leaving every splitter's sizes alone."""
        first_parent = first.parentWidget()
        second_parent = second.parentWidget()
        if not isinstance(first_parent, QSplitter) or not isinstance(second_parent, QSplitter):
            return
        first_index = first_parent.indexOf(first)
        second_index = second_parent.indexOf(second)
        first_sizes = first_parent.sizes()
        second_sizes = second_parent.sizes()

        # Remove both, then re-insert at the recorded indices in that order:
        # correct whether the two share a splitter or not, and whichever way
        # round their indices run (Qt clamps an out-of-range insert to append).
        first.setParent(None)
        second.setParent(None)
        first_parent.insertWidget(first_index, second)
        second_parent.insertWidget(second_index, first)
        first_parent.setSizes(first_sizes)
        if second_parent is not first_parent:
            second_parent.setSizes(second_sizes)

    # ------------------------------------------------------- drag handlers

    def begin_drag(self, panel: WorkspacePanel, global_pos: QPoint) -> bool:
        """Start a retile drag. False when there is nothing to drop onto."""
        if len(self.panels()) < 2 or panel not in self.panels():
            return False
        self._drag_panel = panel
        panel.set_lifted(True)
        self._overlay.setGeometry(self.rect())
        self._overlay.begin(panel)
        self.update_drag(global_pos)
        return True

    def update_drag(self, global_pos: QPoint) -> None:
        """Track the cursor: resolve the hovered panel and its drop zone."""
        if self._drag_panel is None:
            return
        local = self.mapFromGlobal(global_pos)
        target = self.panel_at(local)
        if target is None or target is self._drag_panel:
            self._drag_target = None
            self._drag_zone = None
            self._overlay.update_drag(local, None, None)
            return
        rect = self.panel_rect(target)
        zone = drop_zone_for(rect, local)
        self._drag_target = target
        self._drag_zone = zone
        self._overlay.update_drag(local, indicator_rect(rect, zone), zone)

    def finish_drag(self, global_pos: QPoint) -> None:
        """Commit the drop (if it resolved to a target) and clear drag state."""
        self.update_drag(global_pos)
        panel = self._drag_panel
        target = self._drag_target
        zone = self._drag_zone
        self._end_drag()
        if panel is not None and target is not None and zone is not None:
            self.move_panel(panel, target, zone)
            self.select(panel)

    def _end_drag(self) -> None:
        if self._drag_panel is not None:
            self._drag_panel.set_lifted(False)
        self._drag_panel = None
        self._drag_target = None
        self._drag_zone = None
        self._overlay.end()

    def _on_drag_started(self, panel: WorkspacePanel, global_pos: QPoint) -> None:
        self.begin_drag(panel, global_pos)

    def _on_drag_moved(self, global_pos: QPoint) -> None:
        self.update_drag(global_pos)

    def _on_drag_finished(self, global_pos: QPoint) -> None:
        if self._drag_panel is not None:
            self.finish_drag(global_pos)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._overlay.setGeometry(self.rect())

    def close_panel(self, panel: WorkspacePanel) -> None:
        """Remove ``panel``; silently refuses to close the last one."""
        if len(self.panels()) <= 1 or panel not in self.panels():
            return
        was_selected = panel is self._selected_panel
        if panel is self._drag_panel:  # closed mid-drag: drop the drag first
            self._end_drag()
        self._detach_panel(panel)
        # Announced while the window still exists: anything holding it (the
        # atomic-engineering binding does) must let go before the C++ object
        # under it is gone, not discover the corpse later.
        self.panel_closed.emit(panel)
        panel.deleteLater()

        if was_selected:
            self._selected_panel = None
            remaining = self.panels()
            if remaining:
                self.select(remaining[0])
        self.layout_changed.emit()

    # ------------------------------------------------------------ selection

    def selected_panel(self) -> WorkspacePanel:
        return self._selected_panel  # type: ignore[return-value]  # never None in practice

    def select(self, panel: WorkspacePanel) -> None:
        """Make ``panel`` the exclusive selection (image-panel border accent)."""
        if panel is None or panel is self._selected_panel:
            return
        self._selected_panel = panel
        for candidate in self.panels():
            candidate.image_panel.set_selected(candidate is panel)
        self.selection_changed.emit(panel)

    # -------------------------------------------------------- serialization

    def serialize(self) -> dict[str, Any]:
        """Recursive layout dict: split nodes with sizes, panel nodes with state."""

        def node(widget: QWidget) -> dict[str, Any]:
            if isinstance(widget, WorkspacePanel):
                return {"type": "panel", "state": widget.state()}
            assert isinstance(widget, QSplitter)
            horizontal = widget.orientation() == Qt.Orientation.Horizontal
            return {
                "type": "split",
                "orientation": "h" if horizontal else "v",
                "sizes": list(widget.sizes()),
                "children": [node(widget.widget(i)) for i in range(widget.count())],
            }

        return node(self._root)

    def restore_layout(
        self,
        layout: dict[str, Any],
        loader: Callable[[dict[str, Any], WorkspacePanel], None],
    ) -> None:
        """Rebuild the tree from ``serialize()`` output, calling ``loader`` per panel.

        Loader failures are contained per panel: the tree is always rebuilt in
        full, a failed panel simply stays empty. A malformed layout falls back
        to a single fresh panel.
        """
        # Tear down the current tree.
        self._selected_panel = None
        self._layout.removeWidget(self._root)
        self._root.setParent(None)
        self._root.deleteLater()

        def build(node: Any) -> QWidget | None:
            if not isinstance(node, dict):
                return None
            if node.get("type") == "split":
                orientation = (
                    Qt.Orientation.Horizontal
                    if node.get("orientation") == "h"
                    else Qt.Orientation.Vertical
                )
                splitter = QSplitter(orientation)
                splitter.setChildrenCollapsible(False)
                for child in node.get("children", []):
                    child_widget = build(child)
                    if child_widget is not None:
                        splitter.addWidget(child_widget)
                if splitter.count() == 0:
                    splitter.deleteLater()
                    return None
                if splitter.count() == 1:  # degenerate node: promote the child
                    lone = splitter.widget(0)
                    lone.setParent(None)
                    splitter.deleteLater()
                    return lone
                sizes = node.get("sizes")
                if (
                    isinstance(sizes, list)
                    and len(sizes) == splitter.count()
                    and any(int(s) > 0 for s in sizes)
                ):
                    splitter.setSizes([int(s) for s in sizes])
                return splitter
            if node.get("type") == "panel":
                panel = self._create_panel()
                state = node.get("state")
                if isinstance(state, dict):
                    try:
                        loader(state, panel)
                    except Exception as exc:  # noqa: BLE001 — a bad panel must not kill the tree
                        print(f"workspace: panel restore failed: {exc}", file=sys.stderr)
                self.panel_added.emit(panel)
                return panel
            return None

        root = build(layout)
        if root is None or not isinstance(root, WorkspacePanel | QSplitter):
            root = self._create_panel()
            self.panel_added.emit(root)
        self._root = root
        self._layout.addWidget(root)
        panels = self.panels()
        if panels:
            self.select(panels[0])
        self.layout_changed.emit()

    # ---------------------------------------------------------------- theme

    def set_theme(self, dark: bool) -> None:
        """Cascade the theme to every panel chrome and image panel."""
        self._dark = dark
        for panel in self.panels():
            panel.set_theme(dark)
        self._overlay.set_theme(dark)


__all__ = ["Workspace", "WorkspacePanel"]
