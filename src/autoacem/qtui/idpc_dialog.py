"""Reconstruct iDPC from a stored Panther segment series — the console's door.

A form over :class:`~autoacem.data.panther.ReductionParams`, so the ring, the
high-pass corner and the orientation read in the same units and bounds as the
``idpc`` workflow's own form. The reconstruction itself is
:func:`~autoacem.data.panther.rebuild_idpc`, the same call ``autoacem idpc``
makes on any other machine (DESIGN §3.22).
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout, QWidget

from ..data.panther import ReductionParams
from .forms import ParamsForm


class RebuildIdpcDialog(QDialog):
    """Ring, corner and orientation for one rebuild; nothing touches the column."""

    def __init__(self, key: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Reconstruct iDPC")
        layout = QVBoxLayout(self)
        note = QLabel(
            f"Reconstruct from the stored segments of {key}, with its recorded dark frames. "
            "The raw segments are not changed; the images are stored as a new series."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self._form = ParamsForm(ReductionParams.model_json_schema())
        layout.addWidget(self._form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Reconstruct")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict[str, Any]:
        return self._form.values()

    def params(self) -> ReductionParams:
        return ReductionParams.model_validate(self.values())


__all__ = ["RebuildIdpcDialog"]
