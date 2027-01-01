"""Drag-to-retile: drop-zone geometry and the floating drag overlay.

The workspace is a gapless ``QSplitter`` tree, so "magnetic tiling" needs no
snapping maths: a drop resolves to *where in the tree* the panel is inserted,
and the tree is dense by construction. This module owns the two pieces that
are pure presentation — deciding which zone of a target rectangle the cursor
is in, and painting the lifted panel plus the drop indicator.

Nothing here is ever floated as a real top-level window. The dragged panel
stays put (dimmed) and a translucent snapshot follows the cursor; the tree
surgery happens once, on release. That buys the "lifted" feel without
top-level window ownership, multi-monitor, and focus-stealing problems.
"""

from __future__ import annotations

import enum

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from .theme import palette

# Fraction of a target's width/height that counts as an edge band. Below this
# the drop splits the target; anywhere else in the middle swaps the two panels.
EDGE_BAND = 0.25

# Pixels the cursor must travel on a title bar before a click becomes a drag.
DRAG_THRESHOLD_PX = 6

_PREVIEW_MAX_EDGE = 320  # cap the floating snapshot so it stays a hint
_PREVIEW_OPACITY = 0.72


class DropZone(enum.Enum):
    """Where a drop lands relative to the target panel."""

    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"
    CENTER = "center"

    @property
    def is_edge(self) -> bool:
        return self is not DropZone.CENTER


def drop_zone_for(rect: QRect, pos: QPoint) -> DropZone:
    """Which zone of ``rect`` contains ``pos`` (rect-local coordinates).

    The four edge bands are ``EDGE_BAND`` of the corresponding dimension; the
    nearest edge wins, so corners resolve to whichever band is deeper. Outside
    every band the answer is CENTER, which swaps rather than splits.
    """
    width = max(1, rect.width())
    height = max(1, rect.height())
    rx = (pos.x() - rect.x()) / width
    ry = (pos.y() - rect.y()) / height

    distances = {
        DropZone.LEFT: rx,
        DropZone.RIGHT: 1.0 - rx,
        DropZone.TOP: ry,
        DropZone.BOTTOM: 1.0 - ry,
    }
    zone, distance = min(distances.items(), key=lambda item: item[1])
    return zone if distance < EDGE_BAND else DropZone.CENTER


def indicator_rect(rect: QRect, zone: DropZone) -> QRect:
    """The highlight showing where the panel will land inside ``rect``."""
    if zone is DropZone.CENTER:
        return QRect(rect)
    half_w = max(1, rect.width() // 2)
    half_h = max(1, rect.height() // 2)
    if zone is DropZone.LEFT:
        return QRect(rect.x(), rect.y(), half_w, rect.height())
    if zone is DropZone.RIGHT:
        return QRect(rect.x() + rect.width() - half_w, rect.y(), half_w, rect.height())
    if zone is DropZone.TOP:
        return QRect(rect.x(), rect.y(), rect.width(), half_h)
    return QRect(rect.x(), rect.y() + rect.height() - half_h, rect.width(), half_h)


class DragOverlay(QWidget):
    """Transparent sheet over the workspace: drop indicator + floating snapshot.

    Mouse-transparent by design — the workspace drives it from the drag
    controller, so the overlay never competes for events.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._dark = False
        self._preview: QPixmap | None = None
        self._preview_pos = QPoint()
        self._indicator: QRect | None = None
        self._zone: DropZone | None = None
        self.hide()

    # ------------------------------------------------------------- lifecycle

    def begin(self, source: QWidget) -> None:
        """Snapshot ``source`` as the floating preview and show the overlay."""
        pixmap = source.grab()
        if not pixmap.isNull():
            longest = max(pixmap.width(), pixmap.height())
            if longest > _PREVIEW_MAX_EDGE:
                pixmap = pixmap.scaled(
                    pixmap.size() * (_PREVIEW_MAX_EDGE / longest),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
        self._preview = pixmap
        self._indicator = None
        self._zone = None
        self.raise_()
        self.show()

    def update_drag(self, cursor_pos: QPoint, indicator: QRect | None, zone: DropZone | None) -> None:
        """Move the preview to ``cursor_pos`` and set the drop highlight."""
        self._preview_pos = cursor_pos
        self._indicator = indicator
        self._zone = zone
        self.update()

    def end(self) -> None:
        self._preview = None
        self._indicator = None
        self._zone = None
        self.hide()

    # ---------------------------------------------------------------- paint

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        accent = QColor(palette(self._dark).accent)

        if self._indicator is not None:
            fill = QColor(accent)
            # A swap covers the whole target, so it needs a lighter wash than
            # an edge band or it reads as "the panel goes here entirely".
            fill.setAlpha(48 if self._zone is DropZone.CENTER else 72)
            painter.fillRect(self._indicator, fill)
            pen_color = QColor(accent)
            pen_color.setAlpha(220)
            painter.setPen(pen_color)
            painter.drawRect(self._indicator.adjusted(0, 0, -1, -1))

        if self._preview is not None and not self._preview.isNull():
            painter.setOpacity(_PREVIEW_OPACITY)
            top_left = self._preview_pos - QPoint(
                self._preview.width() // 2, self._preview.height() // 2
            )
            painter.drawPixmap(top_left, self._preview)
            painter.setOpacity(1.0)

        painter.end()


__all__ = [
    "DRAG_THRESHOLD_PX",
    "EDGE_BAND",
    "DragOverlay",
    "DropZone",
    "drop_zone_for",
    "indicator_rect",
]
