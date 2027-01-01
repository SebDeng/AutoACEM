"""Twin ▸ Drift…: what the sample does under the probe, in the units an operator thinks in.

Velocity in nm/s, the settle after a stage move as an amplitude in nm and a
time constant in s, scan noise as an rms in nm. The block that leaves this
dialog is SI, converted once at the edge; the fields it does not own — the
source blur, the detector response, the scan distortion, the flyback — are
carried across from the block the twin acquires under now, exactly as the
sample dialog carries the carrier and the mount offset.

Nothing here is a control on a real column, which is why the entry lives
under Twin and not on the Instrument dock: a column has no drift knob, and
the dock shows only what a column has.
"""

from __future__ import annotations

from pydantic import ValidationError
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from ..config import TwinNoiseConfig

_NM = 1e-9


def _spin(low: float, high: float, decimals: int, step: float, suffix: str) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setSuffix(suffix)
    return spin


class DriftDialog(QDialog):
    """Drift velocity, the post-move settle, and scan noise; the rest rides along."""

    def __init__(self, *, current: TwinNoiseConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Drift")
        self._current = current
        vx, vy = current.drift_velocity_m_per_s
        # ±10 nm/s is a sample that has just been loaded; a quiet room is
        # hundredths. Three decimals is 1 pm/s, below anything a frame sees.
        self.velocity_x = _spin(-10.0, 10.0, 3, 0.01, " nm/s")
        self.velocity_y = _spin(-10.0, 10.0, 3, 0.01, " nm/s")
        self.velocity_x.setValue(vx / _NM)
        self.velocity_y.setValue(vy / _NM)
        self.settle_amplitude = _spin(0.0, 100.0, 2, 0.1, " nm")
        self.settle_amplitude.setValue(current.drift_settle_amplitude_m / _NM)
        # TwinNoiseConfig wants a strictly positive time constant even when
        # the amplitude is zero, so the field cannot reach zero.
        self.settle_time = _spin(0.01, 600.0, 2, 0.5, " s")
        self.settle_time.setValue(current.drift_settle_time_s)
        self.scan_noise = _spin(0.0, 10.0, 3, 0.01, " nm")
        self.scan_noise.setValue(current.scan_noise_rms_m / _NM)
        # What each field shows after rounding to its decimals, against the
        # SI value it was loaded with: an untouched field hands back the
        # block's own number rather than a requantised one (the sample
        # dialog's rule, for the same reason — 1.2345e-11 m/s must not come
        # back as 1.2e-11 because nobody typed it).
        self._loaded: dict[QDoubleSpinBox, tuple[float, float]] = {
            self.velocity_x: (self.velocity_x.value(), vx),
            self.velocity_y: (self.velocity_y.value(), vy),
            self.settle_amplitude: (
                self.settle_amplitude.value(),
                current.drift_settle_amplitude_m,
            ),
            self.settle_time: (self.settle_time.value(), current.drift_settle_time_s),
            self.scan_noise: (self.scan_noise.value(), current.scan_noise_rms_m),
        }
        velocity_row = QHBoxLayout()
        velocity_row.addWidget(self.velocity_x)
        velocity_row.addWidget(self.velocity_y)
        note = QLabel(
            "Positive velocity moves the specimen, so the picture walks the same "
            "way while the scan window stays put. The settle rings along the "
            "direction of every stage move, from the moment it arrives. The "
            "twin's own clock drives all three — instrument time, not the wall."
        )
        note.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Velocity x, y", velocity_row)
        form.addRow("Settle amplitude", self.settle_amplitude)
        form.addRow("Settle time", self.settle_time)
        form.addRow("Scan noise rms", self.scan_noise)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)

    def _si(self, spin: QDoubleSpinBox, factor: float) -> float:
        """The field in SI: the block's own value while untouched, else what it shows."""
        shown, loaded = self._loaded[spin]
        return loaded if spin.value() == shown else spin.value() * factor

    def values(self) -> TwinNoiseConfig:
        """The block these fields describe; raises ValueError on one the model refuses."""
        fields = self._current.model_dump()
        fields.update(
            drift_velocity_m_per_s=(self._si(self.velocity_x, _NM), self._si(self.velocity_y, _NM)),
            drift_settle_amplitude_m=self._si(self.settle_amplitude, _NM),
            drift_settle_time_s=self._si(self.settle_time, 1.0),
            scan_noise_rms_m=self._si(self.scan_noise, _NM),
        )
        try:
            return TwinNoiseConfig(**fields)
        except ValidationError as exc:
            said = [str(error["msg"]).removeprefix("Value error, ") for error in exc.errors()]
            raise ValueError("; ".join(said)) from exc

    def accept(self) -> None:
        try:
            self.values()
        except ValueError as exc:
            QMessageBox.warning(self, "Drift", str(exc))
            return
        super().accept()


__all__ = ["DriftDialog"]
