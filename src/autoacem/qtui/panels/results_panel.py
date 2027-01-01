"""Results panel: the archive browser over the DataStore's disk tier.

Run outputs open in workspace panels on their own; this panel exists to
bring stored results BACK — including those of earlier sessions (the
archival HDF5 files persist). It therefore lists the archival tier only:
ephemeral probe frames (autofocus/stigmate intermediates) would otherwise
flood the gallery twelve-at-a-time and bury the real results.

``refresh`` compares a key-list signature before rebuilding (DESIGN 4.0:
skip redundant work on the GUI thread) — thumbnails are only regenerated
when the set of recent keys actually changed.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QVBoxLayout, QWidget

if TYPE_CHECKING:
    from ...data.store import DataStore

_MAX_KEYS = 20
_THUMB_PX = 96
# DataStore keys are "{prefix}-{YYYYMMDDTHHMMSS}-{hex}"; the caption shows
# the human parts ("single-haadf · 20:10"), the full key stays in the tooltip.
_KEY_RE = re.compile(r"^(?P<prefix>.+)-(?P<stamp>\d{8}T\d{6})-[0-9a-f]+$")


def _caption(key: str, frame_count: int) -> str:
    match = _KEY_RE.match(key)
    if match is None:
        label = key
    else:
        stamp = match.group("stamp")
        label = f"{match.group('prefix')}\n{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"
    if frame_count > 1:
        label += f"  ×{frame_count}"
    return label


def _thumbnail_icon(data: np.ndarray) -> QIcon:
    """Stride-downsample to <=96 px, percentile-stretch to uint8, grayscale icon."""
    array = np.atleast_2d(np.asarray(data))
    stride = max(1, -(-max(array.shape) // _THUMB_PX))  # ceil division
    small = np.asarray(array[::stride, ::stride], dtype=np.float64)
    lo, hi = np.nanpercentile(small, (1.0, 99.0))
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        small = np.nan_to_num(small, nan=lo, posinf=hi, neginf=lo)
        stretched = np.clip((small - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        stretched = np.zeros(small.shape, dtype=np.uint8)
    stretched = np.ascontiguousarray(stretched)
    height, width = stretched.shape
    image = QImage(
        stretched.data, width, height, width, QImage.Format.Format_Grayscale8
    ).copy()  # copy() detaches from the numpy buffer before it goes away
    return QIcon(QPixmap.fromImage(image))


class ResultsPanel(QWidget):
    """Icon grid of the last acquisitions; click emits the DataStore key."""

    key_selected = Signal(str)
    #: A right-click on a series: (key, global position) for the verbs menu.
    context_requested = Signal(str, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._signature: tuple[str, ...] = ()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._list = QListWidget()
        self._list.setViewMode(QListWidget.ViewMode.IconMode)
        self._list.setIconSize(QSize(_THUMB_PX, _THUMB_PX))
        self._list.setUniformItemSizes(True)
        self._list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._list.setMovement(QListWidget.Movement.Static)
        self._list.itemClicked.connect(self._on_item_clicked)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self._list)

    def refresh(self, datastore: DataStore) -> None:
        """Show the newest ``_MAX_KEYS`` archival keys, most recent first.

        Keys embed their timestamp, so the lexical order IS chronological.
        """
        keys = list(reversed(datastore.list_keys(archival_only=True)[-_MAX_KEYS:]))
        signature = tuple(keys)
        if signature == self._signature:
            return  # unchanged — skip the rebuild (DESIGN 4.0)
        self._signature = signature

        self._list.clear()
        for key in keys:
            try:
                frames = datastore.get_frames(key)
            except KeyError:
                continue  # removed between list_keys() and get_frames()
            if not frames:
                continue
            item = QListWidgetItem(
                _thumbnail_icon(frames[0].data), _caption(key, len(frames))
            )
            item.setToolTip(key)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self._list.addItem(item)

    def _on_context_menu(self, pos) -> None:
        item = self._list.itemAt(pos)
        if item is None:
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        if key:
            self.context_requested.emit(str(key), self._list.viewport().mapToGlobal(pos))

    def shown_keys(self) -> list[str]:
        """The keys on show, newest first (for tests and the verbs menu)."""
        return [
            str(self._list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self._list.count())
        ]

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        key = item.data(Qt.ItemDataRole.UserRole)
        if key:
            self.key_selected.emit(str(key))

    def set_theme(self, dark: bool) -> None:
        """No-op: the app-wide QSS already styles QListWidget."""


__all__ = ["ResultsPanel"]
