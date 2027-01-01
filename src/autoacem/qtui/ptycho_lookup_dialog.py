"""Twin ▸ Ptychography lookup…: the 4D-STEM lookup table as a window that recomputes on every edit.

The arithmetic is ``analysis.ptycho_lookup``, the same the ``autoacem
ptycho-lookup`` command prints: the column's geometry at a high tension and
camera length, then one row per current and step — or per target dose, from
which the step follows — with the dose, the field, the drift over the scan,
the raster's SSB limit, the defocus the step needs and whether the probe
still fits the reconstruction's window. The table is a Markdown copy away.

Nothing here touches the column or the twin: it is a calculator over the
instrument numbers in ``analysis.ptycho_lookup``, which is why the entry may
live under Twin on any backend and why ``--gui`` opens it without a console.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..analysis.ptycho_lookup import (
    COLUMN_APERTURE_RAD,
    MATERIALS,
    Column,
    column_aperture_rad,
    lookup,
    render_geometry,
    rows_for,
    tabulate,
)

#: The camera lengths on offer; the combo is editable for any other.
CAMERA_LENGTHS_MM: tuple[int, ...] = (110, 140, 175, 220, 270, 340, 430)
_MODES = ("Steps (A)", "Target doses (e/A2)")
_DEFAULTS = {_MODES[0]: "0.3 0.4 0.5 1 2", _MODES[1]: "1e5 3e4 1e4 3e3 1e3"}


def _numbers(text: str, what: str) -> tuple[float, ...]:
    """A whitespace- or comma-separated list of numbers, or a ValueError naming the field."""
    parts = text.replace(",", " ").split()
    if not parts:
        raise ValueError(f"give at least one {what}")
    try:
        return tuple(float(p) for p in parts)
    except ValueError:
        raise ValueError(f"{what}: {text!r} is not a list of numbers") from None


def _spin(low: float, high: float, decimals: int, step: float, suffix: str) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setSuffix(suffix)
    return spin


class PtychoLookupDialog(QDialog):
    """The lookup table with its inputs beside it; ``markdown()`` and ``text()`` are the copies."""

    def __init__(
        self,
        *,
        parent: QWidget | None = None,
        ht_kv: float = 300.0,
        aperture_mrad: float | None = None,
        camera_length_mm: float = 270.0,
        currents_pa: tuple[float, ...] = (5.0, 10.0),
        frame_ms: float = 1000.0 / 1100.0,
        size: int = 96,
        steps_a: tuple[float, ...] = (),
        doses: tuple[float, ...] = (),
        overlap: float = 3.0,
        drift_pm_s: float = 4.6,
        material: str = "none",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Ptychography lookup")
        self.setModal(False)

        self.ht_kv = _spin(20.0, 300.0, 0, 10.0, " kV")
        self.ht_kv.setValue(ht_kv)
        self.aperture_auto = QCheckBox("use the column's value at this HT")
        self.aperture_auto.setToolTip(
            "known values: "
            + ", ".join(
                f"{v / 1e3:g} kV = {a * 1e3:g} mrad" for v, a in sorted(COLUMN_APERTURE_RAD.items())
            )
            + "; any other HT needs a typed value"
        )
        self.aperture_mrad = _spin(1.0, 60.0, 2, 0.5, " mrad")
        self.aperture_auto.setChecked(aperture_mrad is None)
        if aperture_mrad is not None:
            self.aperture_mrad.setValue(aperture_mrad)
        self.camera_length_mm = QComboBox()
        self.camera_length_mm.setEditable(True)
        self.camera_length_mm.addItems([str(mm) for mm in CAMERA_LENGTHS_MM])
        self.camera_length_mm.setCurrentText(f"{camera_length_mm:g}")
        self.currents_pa = QLineEdit(" ".join(f"{pa:g}" for pa in currents_pa))
        self.currents_pa.setToolTip("one row set per current, pA")
        self.frame_ms = _spin(0.001, 1000.0, 3, 0.1, " ms")
        self.frame_ms.setValue(frame_ms)
        self.frame_ms.setToolTip("per pattern; the EMPAD's floor is 0.91 ms (1100 fps)")
        self.size = QSpinBox()
        self.size.setRange(1, 4096)
        self.size.setValue(size)
        self.mode = QComboBox()
        self.mode.addItems(list(_MODES))
        self.values = QLineEdit()
        if doses and not steps_a:
            self.mode.setCurrentText(_MODES[1])
            self.values.setText(" ".join(f"{d:g}" for d in doses))
        else:
            self.values.setText(
                " ".join(f"{s:g}" for s in steps_a) if steps_a else _DEFAULTS[_MODES[0]]
            )
        self.values.setCursorPosition(0)
        self.values.setToolTip(
            "steps in angstrom, or target doses per scan in e/A2 — the step then follows"
        )
        self.overlap = _spin(1.0, 10.0, 1, 0.5, " steps")
        self.overlap.setValue(overlap)
        self.overlap.setToolTip("the probe diameter the defocus must reach, in steps")
        self.drift_pm_s = _spin(0.0, 1000.0, 1, 0.5, " pm/s")
        self.drift_pm_s.setValue(drift_pm_s)
        self.drift_pm_s.setToolTip("sample drift during the scan; 0 hides the drift column")
        self.material = QComboBox()
        self.material.addItems(sorted(MATERIALS))
        self.material.setCurrentText(material)

        form = QFormLayout()
        form.addRow("High tension", self.ht_kv)
        form.addRow("Semi-angle", self.aperture_mrad)
        form.addRow("", self.aperture_auto)
        form.addRow("Camera length (mm)", self.camera_length_mm)
        form.addRow("Probe currents (pA)", self.currents_pa)
        form.addRow("Frame time", self.frame_ms)
        form.addRow("Scan edge (positions)", self.size)
        form.addRow("Rows by", self.mode)
        form.addRow("Values", self.values)
        form.addRow("Overlap", self.overlap)
        form.addRow("Drift rate", self.drift_pm_s)
        form.addRow("Material", self.material)

        self.summary = QLabel()
        self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setObjectName("ptychoLookupStatus")
        note = QLabel(
            "defocus: |C1| for the probe to cover the overlap (either sign; the twin's C1 < 0 is "
            "underfocus); window: the probe over lambda/angular-pixel, over 100 % wraps in the "
            "reconstruction. Geometry only: dose thresholds and column widths are the twin's."
        )
        note.setWordWrap(True)

        copy_md = QPushButton("Copy as Markdown")
        copy_md.clicked.connect(lambda: self._copy(markdown=True))
        copy_text = QPushButton("Copy as text")
        copy_text.clicked.connect(lambda: self._copy(markdown=False))
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addWidget(copy_md)
        buttons.addWidget(copy_text)
        buttons.addStretch(1)
        buttons.addWidget(close)

        right = QVBoxLayout()
        right.addWidget(self.summary)
        right.addWidget(self.table, 1)
        right.addWidget(self.status)
        right.addWidget(note)
        inputs = QWidget()
        inputs.setLayout(form)
        inputs.setMaximumWidth(430)  # the table is what the window is for
        body = QHBoxLayout()
        body.addWidget(inputs)
        body.addLayout(right, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(body, 1)
        layout.addLayout(buttons)
        self.resize(1380, 560)

        self.aperture_auto.toggled.connect(self._on_aperture_auto)
        self.mode.currentTextChanged.connect(self._on_mode)
        for signal in (
            self.ht_kv.valueChanged,
            self.aperture_mrad.valueChanged,
            self.camera_length_mm.currentTextChanged,
            self.currents_pa.textChanged,
            self.frame_ms.valueChanged,
            self.size.valueChanged,
            self.values.textChanged,
            self.overlap.valueChanged,
            self.drift_pm_s.valueChanged,
            self.material.currentTextChanged,
        ):
            signal.connect(self.refresh)
        self._on_aperture_auto(self.aperture_auto.isChecked())
        self._last_mode = self.mode.currentText()
        self.refresh()

    # -- inputs -----------------------------------------------------------

    def _on_aperture_auto(self, checked: bool) -> None:
        self.aperture_mrad.setEnabled(not checked)
        self.refresh()

    def _on_mode(self, mode: str) -> None:
        """Switching between steps and doses swaps the default list, never a typed one."""
        if self.values.text().strip() in ("", _DEFAULTS[self._last_mode]):
            self.values.setText(_DEFAULTS[mode])
        self._last_mode = mode
        self.refresh()

    def _column(self) -> Column:
        ht_v = self.ht_kv.value() * 1e3
        if self.aperture_auto.isChecked():
            aperture_rad = column_aperture_rad(ht_v)
            self.aperture_mrad.blockSignals(True)
            self.aperture_mrad.setValue(aperture_rad * 1e3)
            self.aperture_mrad.blockSignals(False)
        else:
            aperture_rad = self.aperture_mrad.value() * 1e-3
        try:
            camera_length_m = float(self.camera_length_mm.currentText()) * 1e-3
        except ValueError:
            raise ValueError(
                f"camera length: {self.camera_length_mm.currentText()!r} is not a number of mm"
            ) from None
        return Column(
            ht_v=ht_v,
            aperture_rad=aperture_rad,
            camera_length_m=camera_length_m,
            current_a=self._currents_a()[0],
            frame_s=self.frame_ms.value() * 1e-3,
            scan_size=self.size.value(),
            overlap=self.overlap.value(),
        )

    def _currents_a(self) -> tuple[float, ...]:
        return tuple(pa * 1e-12 for pa in _numbers(self.currents_pa.text(), "probe current"))

    def _inputs(self) -> dict:
        """Everything ``lookup`` takes, read off the widgets; raises ValueError on a bad field."""
        by_dose = self.mode.currentText() == _MODES[1]
        values = _numbers(self.values.text(), "target dose" if by_dose else "step")
        drift = self.drift_pm_s.value()
        return {
            "col": self._column(),
            "currents_a": self._currents_a(),
            "steps_a": () if by_dose else values,
            "doses": values if by_dose else (),
            "drift_m_per_s": None if drift <= 0.0 else drift * 1e-12,
            "material": self.material.currentText(),
        }

    # -- outputs ----------------------------------------------------------

    def refresh(self) -> None:
        """Recompute the table from the fields; a bad field is a status line and an empty table."""
        try:
            inputs = self._inputs()
            col = inputs.pop("col")
            material = inputs.pop("material")
            rows = rows_for(col, **inputs)
            features, lattice_a = MATERIALS[material]
            head, table = tabulate(rows, features=features, lattice_a=lattice_a)
        except ValueError as exc:
            self.status.setText(str(exc))
            self.summary.setText("")
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        self.status.setText("")
        self.summary.setText("\n".join(render_geometry(col)))
        self.table.setColumnCount(len(head))
        self.table.setHorizontalHeaderLabels(head)
        self.table.setRowCount(len(table))
        for i, line in enumerate(table):
            for j, cell in enumerate(line):
                self.table.setItem(i, j, QTableWidgetItem(cell))

    def text(self) -> str:
        """The table as ``autoacem ptycho-lookup`` prints it; raises ValueError on a bad field."""
        inputs = self._inputs()
        return lookup(inputs.pop("col"), **inputs)

    def markdown(self) -> str:
        """The same, as a Markdown table; raises ValueError on a bad field."""
        inputs = self._inputs()
        return lookup(inputs.pop("col"), markdown=True, **inputs)

    def _copy(self, *, markdown: bool) -> None:
        try:
            body = self.markdown() if markdown else self.text()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        QApplication.clipboard().setText(body)
        self.status.setText("copied" + (" as Markdown" if markdown else ""))


__all__ = ["CAMERA_LENGTHS_MM", "PtychoLookupDialog"]
