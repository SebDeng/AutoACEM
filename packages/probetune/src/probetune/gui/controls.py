"""The window's own controls, drawn so that they look the same on Windows, macOS and Linux."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .style import T, caption_font, ui_font


def caption(text: str, colour: str = T.text3) -> QLabel:
    """A small upper-case label: what a section or a number is."""
    label = QLabel(text)
    label.setFont(caption_font())
    label.setStyleSheet(f"color: {colour};")
    return label


def muted(text: str = "", px: int = 12) -> QLabel:
    label = QLabel(text)
    label.setFont(ui_font(px))
    label.setStyleSheet(f"color: {T.text2};")
    label.setWordWrap(True)
    return label


def hairline() -> QFrame:
    line = QFrame()
    line.setObjectName("hairline")
    line.setFixedHeight(1)
    return line


class Segmented(QFrame):
    """A row of choices, all in view, one chosen."""

    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], value: str | None = None) -> None:
        super().__init__()
        self.setObjectName("segmented")
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.buttons: dict[str, QPushButton] = {}
        for key, text in options:
            button = QPushButton(text)
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFont(ui_font(12))
            button.setChecked(key == (value if value is not None else options[0][0]))
            button.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
            self._group.addButton(button)
            row.addWidget(button, 1)
            self.buttons[key] = button

    def value(self) -> str:
        return next(k for k, b in self.buttons.items() if b.isChecked())

    def set_value(self, key: str) -> None:
        self.buttons[key].setChecked(True)


class ModeCard(QAbstractButton):
    """One way to run: its name, and what it costs."""

    def __init__(self, title: str, detail: str) -> None:
        super().__init__()
        self.setCheckable(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(38)
        self.title, self.detail = title, detail

    def sizeHint(self) -> QSize:
        return QSize(220, 38)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, enabled = self.isChecked(), self.isEnabled()
        box = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if on:
            fill, edge = T.accent_soft, T.accent if enabled else T.line_strong
        else:
            hovered = self.underMouse() and enabled
            fill, edge = (T.hover if hovered else T.raised), T.line
        p.setPen(QPen(QColor(edge), 1))
        p.setBrush(QColor(fill))
        p.drawRoundedRect(box, 8, 8)
        inner = box.adjusted(12, 0, -12, 0)
        p.setFont(ui_font(13, QFont.Weight.Medium))
        p.setPen(QColor(T.text if enabled else T.text3))
        p.drawText(inner, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.title)
        p.setFont(ui_font(12))
        p.setPen(QColor(T.text2 if enabled else T.text3))
        p.drawText(inner, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.detail)
        p.end()


class WordBox(QAbstractButton):
    """Something only the operator can vouch for. Unticked is the safe way round."""

    def __init__(self, title: str, detail: str) -> None:
        super().__init__()
        self.setCheckable(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(38)
        self.title, self.detail = title, detail

    def sizeHint(self) -> QSize:
        return QSize(220, 38)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, enabled = self.isChecked(), self.isEnabled()
        box = QRectF(0.5, 3.5, 16, 16)
        if on:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(T.accent if enabled else T.line_strong))
        else:
            edge = T.text3 if (self.underMouse() and enabled) else T.line_strong
            p.setPen(QPen(QColor(edge), 1))
            p.setBrush(QColor(T.surface))
        p.drawRoundedRect(box, 4, 4)
        if on:
            tick = QPainterPath(QPointF(4.5, 11.5))
            tick.lineTo(QPointF(7.5, 14.5))
            tick.lineTo(QPointF(12.5, 8.5))
            pen = QPen(QColor(T.on_accent), 1.8)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(tick)
        p.setFont(ui_font(13))
        p.setPen(QColor(T.text if enabled else T.text3))
        p.drawText(QRectF(26, 0, self.width() - 26, 21), Qt.AlignmentFlag.AlignVCenter, self.title)
        p.setFont(ui_font(11))
        p.setPen(QColor(T.text2 if enabled else T.text3))
        p.drawText(QRectF(26, 20, self.width() - 26, 17), Qt.AlignmentFlag.AlignVCenter, self.detail)
        p.end()


class StatusDot(QWidget):
    """One thing that is true or not, in a word and a dot.

    The dot's shape says it without colour: filled is a reading, hollow is an old one.
    """

    def __init__(self, text: str, *, keep_whole: bool = False) -> None:
        super().__init__()
        self._text = text
        self._keep_whole = keep_whole
        self._colour = T.text3
        self._filled = False
        self._ink = T.text3
        self.setFont(ui_font(12))

    def text(self) -> str:
        return self._text

    def sizeHint(self) -> QSize:
        return QSize(QFontMetrics(self.font()).horizontalAdvance(self._text) + 16, 22)

    def minimumSizeHint(self) -> QSize:
        # The run's own status is not cut off mid-word. The header's row of them must not set the
        # window's width: at Windows's wider fonts it would come to 1482 px, past a 1280 px screen.
        return self.sizeHint() if self._keep_whole else super().minimumSizeHint()

    def _set(self, text: str, colour: str, filled: bool, ink: str, detail: str) -> None:
        self._text, self._colour, self._filled, self._ink = text, colour, filled, ink
        self.setToolTip(detail)
        self.updateGeometry()
        self.update()

    def show_state(self, ok: bool | None, text: str, detail: str = "") -> None:
        if ok is None:
            self._set(text, T.text3, False, T.text3, detail)
        elif ok:
            self._set(text, T.good, True, T.text2, detail)
        else:
            self._set(text, T.bad, True, T.bad, detail)

    def show_warning(self, text: str, detail: str = "") -> None:
        self._set(text, T.warn, True, T.warn, detail)

    def dim(self) -> None:
        """An old reading: still said, no longer claimed."""
        self.show_state(None, self._text, self.toolTip())

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = self.height() / 2
        if self._filled:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(self._colour))
        else:
            p.setPen(QPen(QColor(self._colour), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(4.5, y), 3.5, 3.5)
        p.setPen(QColor(self._ink))
        p.setFont(self.font())
        p.drawText(QRectF(14, 0, self.width() - 14, self.height()), Qt.AlignmentFlag.AlignVCenter,
                   self._text)
        p.end()


class Pill(QLabel):
    """Where this window is pointed. It must be impossible to mistake one for the other."""

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def show_simulator(self, text: str) -> None:
        self.setText(text)
        self.setStyleSheet(
            f"color: {T.text2}; background: {T.raised}; border: 1px solid {T.line_strong};"
            "border-radius: 11px; padding: 3px 10px;"
        )

    def show_live(self, text: str) -> None:
        self.setText(text)
        self.setStyleSheet(
            f"color: {T.warn}; background: {T.warn_soft}; border: 1px solid {T.warn};"
            "border-radius: 11px; padding: 3px 10px;"
        )


def draw_mark(p: QPainter, cx: float, cy: float, radius: float) -> None:
    """A focused probe, as the computed image shows one: a bright core in its diffraction rings."""
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(Qt.BrushStyle.NoBrush)
    outer = QColor(T.accent)
    outer.setAlphaF(0.35)
    p.setPen(QPen(outer, max(1.0, radius * 0.11)))
    p.drawEllipse(QPointF(cx, cy), radius, radius)
    middle = QColor(T.accent)
    middle.setAlphaF(0.7)
    p.setPen(QPen(middle, max(1.0, radius * 0.12)))
    p.drawEllipse(QPointF(cx, cy), radius * 0.62, radius * 0.62)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(T.text))
    p.drawEllipse(QPointF(cx, cy), radius * 0.27, radius * 0.27)


class Mark(QWidget):
    def __init__(self, size: int = 22) -> None:
        super().__init__()
        self.setFixedSize(size, size)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        draw_mark(p, self.width() / 2, self.height() / 2, self.width() / 2 - 1.5)
        p.end()


def app_icon() -> QIcon:
    icon = QIcon()
    for size in (16, 32, 64, 128):
        pixmap = QPixmap(size, size)
        pixmap.fill(QColor(T.surface))
        p = QPainter(pixmap)
        draw_mark(p, size / 2, size / 2, size / 2 - max(1.0, size * 0.08))
        p.end()
        icon.addPixmap(pixmap)
    return icon


def section(title: str, *widgets: QWidget) -> QWidget:
    """A titled group of the sidebar."""
    box = QWidget()
    column = QVBoxLayout(box)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(6)
    column.addWidget(caption(title))
    for widget in widgets:
        column.addWidget(widget)
    return box


__all__ = [
    "Mark",
    "ModeCard",
    "Pill",
    "Segmented",
    "StatusDot",
    "WordBox",
    "app_icon",
    "caption",
    "hairline",
    "muted",
    "section",
]
