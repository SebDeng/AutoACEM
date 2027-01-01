"""Settings ▸ Live view…: the frame edge and dwell the free-running view scans at.

Two numbers and the one consequence the operator is trading against: how
long a frame takes. The label under the fields recomputes it as they type,
so "1024 px at 20 µs" reads as "21 s per frame" before Ok is pressed rather
than after the view has stopped feeling live.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .preferences import (
    DEFAULT_LIVE_VIEW_DWELL_US,
    DEFAULT_LIVE_VIEW_SIZE_PX,
    MAX_LIVE_VIEW_DWELL_US,
    MAX_LIVE_VIEW_SIZE_PX,
    MIN_LIVE_VIEW_DWELL_US,
    MIN_LIVE_VIEW_SIZE_PX,
    LiveViewPreference,
)


def frame_time_text(pref: LiveViewPreference) -> str:
    """'≈ 0.26 s per frame' — the scan alone; the column adds its own overheads."""
    seconds = pref.frame_time_s
    if seconds < 1.0:
        return f"≈ {seconds * 1e3:.0f} ms per frame"
    return f"≈ {seconds:.1f} s per frame"


class LiveViewDialog(QDialog):
    """Frame edge in pixels, dwell in microseconds, and what one frame costs."""

    def __init__(self, *, current: LiveViewPreference, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Live view")
        self.size_spin = QSpinBox()
        self.size_spin.setRange(MIN_LIVE_VIEW_SIZE_PX, MAX_LIVE_VIEW_SIZE_PX)
        self.size_spin.setSingleStep(128)
        self.size_spin.setSuffix(" px")
        self.size_spin.setValue(current.size_px)
        self.dwell_spin = QDoubleSpinBox()
        self.dwell_spin.setRange(MIN_LIVE_VIEW_DWELL_US, MAX_LIVE_VIEW_DWELL_US)
        self.dwell_spin.setDecimals(2)
        self.dwell_spin.setSingleStep(0.5)
        self.dwell_spin.setSuffix(" µs")
        self.dwell_spin.setValue(current.dwell_us)
        self.frame_time = QLabel()
        self.size_spin.valueChanged.connect(self._refresh_frame_time)
        self.dwell_spin.valueChanged.connect(self._refresh_frame_time)
        self._refresh_frame_time()
        hint = QLabel(
            f"Frame rate beats pixel count for framing and focusing; the shipped "
            f"default is {DEFAULT_LIVE_VIEW_SIZE_PX} px at {DEFAULT_LIVE_VIEW_DWELL_US:g} µs. "
            "A running live view restarts with the new scan."
        )
        hint.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Frame size", self.size_spin)
        form.addRow("Dwell", self.dwell_spin)
        form.addRow("Scan time", self.frame_time)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(buttons)

    def _refresh_frame_time(self) -> None:
        self.frame_time.setText(frame_time_text(self.values()))

    def values(self) -> LiveViewPreference:
        return LiveViewPreference(size_px=self.size_spin.value(), dwell_us=self.dwell_spin.value())


__all__ = ["LiveViewDialog", "frame_time_text"]
