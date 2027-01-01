"""Claude's view: the pictures Claude has looked at, beside its terminal (DESIGN §3.26).

Only the pictures, not the code or the text it reads: which image Claude is looking at
is the one thing its terminal cannot show. Each picture that reaches Claude lands here:
one it opened with Read (reported by the hook in ``terminal.seen``), one the operator
sent from an image window, pasted or dropped. The newest is shown, scaled to the pane;
◀ ▶ step through the session's history; a picture rendered from a stored frame offers
"Open in workspace", which opens the frame itself with the console's tools rather than
its PNG.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..terminal.views import caption, load_sidecar

#: The history the pane keeps in memory; the spool on disk keeps everything.
HISTORY_LIMIT = 500

_SOURCES = {
    "read": "Claude read",
    "sent": "you sent",
    "pasted": "you pasted",
    "dropped": "you dropped",
}


@dataclass
class Picture:
    image: Path
    source: str
    time: str
    #: Read when the picture is first shown, not when it joins the history: a
    #: reopened session can hold hundreds, on a network share.
    sidecar: dict | None = None
    sidecar_read: bool = False


class FitLabel(QLabel):
    """A picture scaled to fit, aspect kept, re-scaled whenever the label resizes."""

    double_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Ignored: the splitter may shrink the pane below the picture's size.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(QSize(80, 60))

    def set_picture(self, pixmap: QPixmap | None, *, missing: str = "") -> None:
        self._pixmap = pixmap if pixmap is not None and not pixmap.isNull() else None
        if self._pixmap is None:
            self.setPixmap(QPixmap())
            self.setText(missing)
        else:
            self.setText("")
            self._rescale()

    def has_picture(self) -> bool:
        return self._pixmap is not None

    def resizeEvent(self, event: QResizeEvent) -> None:  # Qt override
        super().resizeEvent(event)
        self._rescale()

    def mouseDoubleClickEvent(self, event) -> None:  # Qt override
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)

    def _rescale(self) -> None:
        if self._pixmap is None or self.width() < 2 or self.height() < 2:
            return
        self.setPixmap(
            self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class ClaudeViewPane(QWidget):
    """The pictures Claude has seen, newest shown."""

    #: "Open in workspace" on a picture of a stored frame: (key, frame index).
    open_key_requested = Signal(str, int)

    def __init__(self, trusted_root: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("claudeViewPane")
        self._trusted = trusted_root
        self._pictures: list[Picture] = []
        self._index = -1
        self._large: QDialog | None = None

        title = QLabel("Claude's view")
        title.setObjectName("dimLabel")
        self._previous = self._button(
            "◀", "Previous picture", lambda: self.show_index(self._index - 1)
        )
        self._position = QLabel("")
        self._position.setObjectName("dimLabel")
        self._next = self._button("▶", "Next picture", lambda: self.show_index(self._index + 1))
        self._open_key = self._button(
            "Open in workspace",
            "Open the stored frame this picture shows, with the console's tools",
        )
        self._open_key.clicked.connect(self._on_open_key)
        self._enlarge = self._button(
            "⤢", "Open this picture in a window of its own", self.open_large
        )
        header = QHBoxLayout()
        header.setContentsMargins(6, 2, 4, 2)
        header.addWidget(title)
        header.addStretch(1)
        for widget in (self._previous, self._position, self._next, self._open_key, self._enlarge):
            header.addWidget(widget)

        self._picture = FitLabel()
        self._picture.double_clicked.connect(self.open_large)
        self._caption = QLabel("Pictures Claude looks at appear here.")
        self._caption.setObjectName("dimLabel")
        self._caption.setWordWrap(True)
        self._caption.setTextFormat(Qt.TextFormat.PlainText)
        self._caption.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(header)
        layout.addWidget(self._picture, 1)
        layout.addWidget(self._caption)
        self._sync()

    @staticmethod
    def _button(text: str, tooltip: str, slot=None) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.setAutoRaise(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if slot is not None:
            button.clicked.connect(slot)
        return button

    # -- public surface -----------------------------------------------------------

    @property
    def pictures(self) -> list[Picture]:
        return list(self._pictures)

    @property
    def current(self) -> Picture | None:
        return self._pictures[self._index] if 0 <= self._index < len(self._pictures) else None

    def add(self, image: Path, source: str, time: str = "", *, show: bool = True) -> Picture:
        """Append a picture to the history; ``show`` makes it the one on view."""
        picture = Picture(Path(image), source, time)
        self._pictures.append(picture)
        if len(self._pictures) > HISTORY_LIMIT:
            del self._pictures[0]
            self._index = max(-1, self._index - 1)
        if show or self._index < 0:
            self.show_index(len(self._pictures) - 1)
        else:
            self._sync()
        return picture

    def show_index(self, index: int) -> None:
        if not self._pictures:
            return
        self._index = max(0, min(int(index), len(self._pictures) - 1))
        picture = self._pictures[self._index]
        if not picture.sidecar_read:
            picture.sidecar_read = True
            if self._trusted is not None:
                picture.sidecar = load_sidecar(picture.image, self._trusted)
        pixmap = QPixmap(str(picture.image)) if picture.image.is_file() else None
        self._picture.set_picture(pixmap, missing=f"{picture.image.name}: no longer on disk")
        self._caption.setText(self._caption_for(picture))
        self._caption.setToolTip(str(picture.image))
        self._sync()
        if self._large is not None and self._large.isVisible():
            self._fill_large()

    def open_large(self) -> None:
        """The current picture in a resizable window of its own (double-click does it too)."""
        if self.current is None:
            return
        if self._large is None:
            self._large = QDialog(self)
            self._large.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
            label = FitLabel(self._large)
            layout = QVBoxLayout(self._large)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(label)
            self._large.resize(900, 900)
        self._fill_large()
        self._large.show()
        self._large.raise_()

    # -- internals ----------------------------------------------------------------

    def _fill_large(self) -> None:
        picture = self.current
        if self._large is None or picture is None:
            return
        self._large.setWindowTitle(f"Claude's view — {picture.image.name}")
        label = self._large.findChild(FitLabel)
        pixmap = QPixmap(str(picture.image)) if picture.image.is_file() else None
        label.set_picture(pixmap, missing="no longer on disk")

    def _caption_for(self, picture: Picture) -> str:
        who = _SOURCES.get(picture.source, picture.source)
        when = _clock(picture.time)
        line = f"{who} · {picture.image.name}" + (f" · {when}" if when else "")
        if picture.sidecar:
            detail = caption(picture.sidecar)
            if detail:
                line += f"\n{detail}"
        return line

    def _on_open_key(self) -> None:
        picture = self.current
        if picture is None or not picture.sidecar or not picture.sidecar.get("key"):
            return
        self.open_key_requested.emit(
            str(picture.sidecar["key"]), int(picture.sidecar.get("frame") or 0)
        )

    def _sync(self) -> None:
        count = len(self._pictures)
        self._position.setText(f"{self._index + 1}/{count}" if count else "")
        self._previous.setEnabled(self._index > 0)
        self._next.setEnabled(0 <= self._index < count - 1)
        picture = self.current
        self._open_key.setVisible(bool(picture and picture.sidecar and picture.sidecar.get("key")))
        self._enlarge.setEnabled(picture is not None)


def _clock(stamp: str) -> str:
    """An ISO time as the local wall clock (HH:MM:SS); the raw text if it is not one."""
    if not stamp:
        return ""
    try:
        return datetime.fromisoformat(stamp).astimezone().strftime("%H:%M:%S")
    except ValueError:
        return stamp


__all__ = ["HISTORY_LIMIT", "ClaudeViewPane", "FitLabel", "Picture"]
