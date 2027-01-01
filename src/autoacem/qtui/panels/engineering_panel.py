"""The Atomic engineering dock: bound to one frame, draw, run, witness, keep.

Pure UI. It shows what the controller gives it (a record, a readout, the
session's record list) and reports what the operator does (a tool, an edit,
Run). It never touches the store or the instrument.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...engineering import (
    EngineeringRecord,
    Estimate,
    Programme,
    Shape,
    axis_aligned_angle,
    readout,
)
from ..theme import palette

_TOOLS: tuple[tuple[str, str, str], ...] = (
    ("points", "Point", "Click atom sites; each click is one park."),
    ("path", "Path", "Click vertices, Enter or double-click to finish."),
    (
        "region",
        "Region",
        "Drag a box; the scan generator scans it in place, or the beam parks over it once turned.",
    ),
)
#: One exposure per shape, shown where the operator thinks in it. The model
#: keeps seconds; a park is milliseconds and a scanned pixel microseconds, so
#: the dock counts in µs and converts at the door.
_DWELL_MIN_US, _DWELL_MAX_US = 0.1, 1e7
#: Playback speeds the preview offers, and what each multiplies beam time by.
#: "instant" is infinite: the walk is over before the frame is painted.
_SPEEDS: tuple[tuple[str, float], ...] = (
    ("1×", 1.0),
    ("10×", 10.0),
    ("100×", 100.0),
    ("instant", math.inf),
)
#: The estimate table, in the order it is read: what the row is called, and
#: how the number is written.
_ESTIMATE_ROWS: tuple[tuple[str, str], ...] = (
    ("stops", "count"),
    ("pixels scanned", "count"),
    ("beam time", "seconds"),
    ("parked beam · column", "seconds"),
    ("wall time · twin", "seconds"),
    ("wall time · column", "seconds"),
)


def _seconds(value: float) -> str:
    return f"{value:.3g} s" if value < 100 else f"{value:.0f} s"


class EngineeringPanel(QWidget):
    tool_changed = Signal(object)
    undo_requested = Signal()
    delete_shape_requested = Signal()
    shape_selected = Signal(str)
    shape_params_changed = Signal(str, dict)
    record_params_changed = Signal(dict)
    preview_requested = Signal()
    run_requested = Signal()
    comparison_requested = Signal()
    record_selected = Signal(str)
    open_reference_requested = Signal(str)
    open_witness_requested = Signal(str, int)
    delete_record_requested = Signal(str)
    new_record_requested = Signal()
    play_requested = Signal(bool)
    speed_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dark = False
        self._record: EngineeringRecord | None = None
        self._selected: str | None = None
        self._records: list[EngineeringRecord] = []
        self._drawing_enabled = True
        self._record_editable = False
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(6)

        self._binding = QLabel("not bound — press ⚛ on a window")
        self._binding.setObjectName("dimLabel")
        self._binding.setWordWrap(True)
        layout.addWidget(self._binding)

        tools = QHBoxLayout()
        tools.setSpacing(4)
        self._tools: dict[str, QToolButton] = {}
        for kind, label, tip in _TOOLS:
            button = QToolButton()
            button.setText(label)
            button.setToolTip(tip)
            button.setCheckable(True)
            button.clicked.connect(lambda checked, k=kind: self._on_tool_clicked(k, checked))
            self._tools[kind] = button
            tools.addWidget(button)
        tools.addStretch(1)
        self._undo_button = QToolButton()
        self._undo_button.setText("Undo")
        self._undo_button.setToolTip("Undo the last edit (Ctrl+Z on the image).")
        self._undo_button.clicked.connect(self.undo_requested)
        tools.addWidget(self._undo_button)
        self._delete_button = QToolButton()
        self._delete_button.setText("Delete")
        self._delete_button.setToolTip("Remove the selected shape (Delete on the image).")
        self._delete_button.clicked.connect(self.delete_shape_requested)
        tools.addWidget(self._delete_button)
        layout.addLayout(tools)

        self._shape_list = QListWidget()
        self._shape_list.setMaximumHeight(120)
        self._shape_list.currentRowChanged.connect(self._on_shape_row)
        layout.addWidget(self._shape_list)

        editor = QGroupBox("Shape")
        form = self._editor_form = QFormLayout(editor)
        self._dwell_spin = QDoubleSpinBox()
        self._dwell_spin.setDecimals(4)
        self._dwell_spin.setRange(_DWELL_MIN_US, _DWELL_MAX_US)
        self._dwell_spin.setSuffix(" µs")
        self._dwell_spin.valueChanged.connect(
            lambda v: self._emit_shape({"dwell_s": float(v) * 1e-6})
        )
        self._dwell_label = QLabel("Dwell")
        form.addRow(self._dwell_label, self._dwell_spin)
        self._pitch_spin = QDoubleSpinBox()
        self._pitch_spin.setDecimals(3)
        self._pitch_spin.setRange(0.01, 1000.0)
        self._pitch_spin.setSuffix(" nm")
        self._pitch_spin.valueChanged.connect(
            lambda v: self._emit_shape({"pitch_m": float(v) * 1e-9})
        )
        form.addRow("Pitch", self._pitch_spin)
        self._passes_spin = QSpinBox()
        self._passes_spin.setRange(1, 1000)
        self._passes_spin.valueChanged.connect(lambda v: self._emit_shape({"passes": int(v)}))
        form.addRow("Passes", self._passes_spin)
        self._scan_type = QComboBox()
        self._scan_type.addItems(["serpentine", "raster"])
        self._scan_type.currentTextChanged.connect(lambda t: self._emit_shape({"scan_type": t}))
        form.addRow("Scan type", self._scan_type)
        self._angle_spin = QDoubleSpinBox()
        self._angle_spin.setDecimals(1)
        self._angle_spin.setRange(-180.0, 180.0)
        self._angle_spin.setSuffix("°")
        self._angle_spin.setToolTip(
            "Turn the box about its centre. A turned region is parked over "
            "pixel by pixel — the scan coils are never rotated."
        )
        self._angle_spin.valueChanged.connect(
            lambda v: self._emit_shape({"angle_rad": math.radians(float(v))})
        )
        form.addRow("Angle", self._angle_spin)
        self._closed_check = QCheckBox("closed path")
        self._closed_check.toggled.connect(lambda c: self._emit_shape({"closed": bool(c)}))
        form.addRow("", self._closed_check)
        layout.addWidget(editor)

        record_box = QGroupBox("Record")
        record_form = QFormLayout(record_box)
        self._label_edit = QLineEdit()
        self._label_edit.editingFinished.connect(
            lambda: self._emit_record({"label": self._label_edit.text().strip()})
        )
        record_form.addRow("Label", self._label_edit)
        self._cycles_spin = QSpinBox()
        self._cycles_spin.setRange(1, 100)
        self._cycles_spin.valueChanged.connect(lambda v: self._emit_record({"cycles": int(v)}))
        record_form.addRow("Cycles", self._cycles_spin)
        self._schedule_combo = QComboBox()
        self._schedule_combo.addItems(["sequential", "interleaved"])
        self._schedule_combo.setToolTip(
            "sequential: finish one shape before starting the next.\n"
            "interleaved: one pass of every shape in turn, round after round."
        )
        self._schedule_combo.currentTextChanged.connect(
            lambda t: self._emit_record({"schedule": t})
        )
        record_form.addRow("Schedule", self._schedule_combo)
        self._budget_spin = QDoubleSpinBox()
        self._budget_spin.setDecimals(1)
        self._budget_spin.setRange(0.1, 1e5)
        self._budget_spin.setSuffix(" s")
        self._budget_spin.valueChanged.connect(
            lambda v: self._emit_record({"max_exposure_s": float(v)})
        )
        record_form.addRow("Max exposure", self._budget_spin)
        self._blank_check = QCheckBox("blank between shapes")
        self._blank_check.toggled.connect(lambda c: self._emit_record({"blank_between": bool(c)}))
        record_form.addRow("", self._blank_check)
        layout.addWidget(record_box)

        self._footer = QLabel("")
        self._footer.setWordWrap(True)
        layout.addWidget(self._footer)

        layout.addWidget(self._build_toolpath_box())

        actions = QHBoxLayout()
        self._preview_button = QPushButton("Preview")
        self._preview_button.clicked.connect(self.preview_requested)
        self._run_button = QPushButton("Run")
        self._run_button.clicked.connect(self.run_requested)
        self._comparison_button = QPushButton("Scan comparison")
        self._comparison_button.setToolTip(
            "Scan one more frame at the reference's settings into a new window."
        )
        self._comparison_button.clicked.connect(self.comparison_requested)
        for button in (self._preview_button, self._run_button, self._comparison_button):
            actions.addWidget(button)
        layout.addLayout(actions)

        self._status = QLabel("")
        self._status.setObjectName("dimLabel")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        records_box = QGroupBox("Records in this session")
        records_layout = QVBoxLayout(records_box)
        self._record_list = QListWidget()
        self._record_list.currentRowChanged.connect(self._on_record_row)
        records_layout.addWidget(self._record_list)
        record_actions = QHBoxLayout()
        self._open_reference_button = QPushButton("Open reference")
        self._open_reference_button.clicked.connect(self._on_open_reference)
        self._open_witness_button = QPushButton("Open witness")
        self._open_witness_button.clicked.connect(self._on_open_witness)
        self._new_record_button = QPushButton("New")
        self._new_record_button.clicked.connect(self.new_record_requested)
        self._delete_record_button = QPushButton("Delete")
        self._delete_record_button.clicked.connect(self._on_delete_record)
        for button in (
            self._open_reference_button,
            self._open_witness_button,
            self._new_record_button,
            self._delete_record_button,
        ):
            record_actions.addWidget(button)
        records_layout.addLayout(record_actions)
        layout.addWidget(records_box, 1)

        self.show_record(None, selected=None)
        self.set_drawing_enabled(self._drawing_enabled)

    # -- toolpath -------------------------------------------------------------

    def _build_toolpath_box(self) -> QGroupBox:
        """Play the compiled programme, and price it — no instrument involved."""
        box = QGroupBox("Toolpath")
        outer = QVBoxLayout(box)
        outer.setSpacing(4)
        controls = QHBoxLayout()
        controls.setSpacing(4)
        self._play_button = QToolButton()
        self._play_button.setText("Play")
        self._play_button.setCheckable(True)
        self._play_button.setToolTip(
            "Walk a marker over the compiled programme on the bound window. "
            "The preview reads the record only; it never touches the column."
        )
        self._play_button.toggled.connect(self._on_play_toggled)
        controls.addWidget(self._play_button)
        self._speed_combo = QComboBox()
        self._speed_combo.addItems([name for name, _ in _SPEEDS])
        self._speed_combo.setToolTip("1× walks in real beam time; instant jumps to the end.")
        self._speed_combo.currentTextChanged.connect(self._on_speed_changed)
        controls.addWidget(self._speed_combo)
        controls.addStretch(1)
        outer.addLayout(controls)
        self._pass_label = QLabel("")
        self._pass_label.setObjectName("dimLabel")
        self._pass_label.setWordWrap(True)
        outer.addWidget(self._pass_label)
        estimate_form = QFormLayout()
        estimate_form.setContentsMargins(0, 0, 0, 0)
        estimate_form.setSpacing(2)
        self._estimate_values: dict[str, QLabel] = {}
        for name, _ in _ESTIMATE_ROWS:
            value = QLabel("—")
            self._estimate_values[name] = value
            estimate_form.addRow(name, value)
        outer.addLayout(estimate_form)
        self._warn_label = QLabel("")
        self._warn_label.setObjectName("warnLabel")
        self._warn_label.setWordWrap(True)
        self._warn_label.setVisible(False)
        outer.addWidget(self._warn_label)
        return box

    @property
    def speed(self) -> float:
        return dict(_SPEEDS).get(self._speed_combo.currentText(), 1.0)

    def show_toolpath(
        self, pass_text: str, estimate: Estimate | None, warnings: Sequence[str] = ()
    ) -> None:
        """The pass under the marker, what the programme costs, and what it risks."""
        self._pass_label.setText(pass_text)
        numbers: dict[str, str] = {}
        if estimate is not None:
            numbers = {
                "stops": f"{estimate.stops}",
                "pixels scanned": f"{estimate.pixels_scanned}",
                "beam time": _seconds(estimate.beam_s),
                # What the parks really deposit on a column whose per-park
                # overhead outlasts the dwell: the exposure is the overhead.
                "parked beam · column": _seconds(estimate.parked_beam_s_column),
                "wall time · twin": _seconds(estimate.wall_s_twin),
                "wall time · column": _seconds(estimate.wall_s_column),
            }
        for name, label in self._estimate_values.items():
            label.setText(numbers.get(name, "—"))
        text = "\n".join(warnings)
        self._warn_label.setText(text)
        self._warn_label.setVisible(bool(text))

    def set_playing(self, playing: bool) -> None:
        """Show the animation's state without reporting it back as a click."""
        self._play_button.blockSignals(True)
        self._play_button.setChecked(playing)
        self._play_button.blockSignals(False)
        self._play_button.setText("Pause" if playing else "Play")

    def _on_play_toggled(self, checked: bool) -> None:
        self._play_button.setText("Pause" if checked else "Play")
        self.play_requested.emit(bool(checked))

    def _on_speed_changed(self, name: str) -> None:
        self.speed_changed.emit(dict(_SPEEDS).get(name, 1.0))

    # -- tools ----------------------------------------------------------------

    @property
    def tool(self) -> str | None:
        return next((k for k, b in self._tools.items() if b.isChecked()), None)

    def set_tool(self, kind: str | None) -> None:
        for other, button in self._tools.items():
            button.blockSignals(True)
            button.setChecked(other == kind)
            button.blockSignals(False)

    def _on_tool_clicked(self, kind: str, checked: bool) -> None:
        for other, button in self._tools.items():
            if other != kind and button.isChecked():
                button.setChecked(False)
        self.tool_changed.emit(kind if checked else None)

    def set_drawing_enabled(self, enabled: bool) -> None:
        self._drawing_enabled = enabled
        self._sync_run_buttons()

    # -- record ---------------------------------------------------------------

    def set_binding(self, text: str | None, suspended: bool = False) -> None:
        if text is None:
            self._binding.setText("not bound — press ⚛ on a window")
        elif suspended:
            self._binding.setText(f"{text} — bound frame not shown in its window")
        else:
            self._binding.setText(text)

    def show_record(
        self,
        record: EngineeringRecord | None,
        selected: str | None,
        editable: bool = True,
        programme: Programme | None = None,
    ) -> None:
        """Show a record; a run makes it evidence, and evidence is read-only.

        ``editable`` is the controller's veto (a record drawn on another
        frame); the record's own state is the rest of the answer — only a
        draft takes tools, shape edits and record edits.

        ``programme`` is the compile the controller is already holding for
        this record. Given one, the readout prices it instead of compiling a
        second — the dock is redrawn on every edit, and a region's compile is
        not something to do twice per keystroke.
        """
        self._record = record
        self._selected = selected
        self._record_editable = editable and record is not None and record.state == "draft"
        self._syncing = True
        try:
            self._shape_list.clear()
            if record is None:
                self._footer.setText("")
                self._label_edit.setText("")
                self._sync_editor(None)
            else:
                out = readout(record, programme=programme)
                per = {s.shape_id: s for s in out.shapes}
                for n, shape in enumerate(record.shapes, start=1):
                    r = per[shape.shape_id]
                    item = QListWidgetItem(
                        f"{n} · {shape.kind} · {r.stops} stops · {_seconds(r.seconds)}"
                    )
                    item.setData(Qt.ItemDataRole.UserRole, shape.shape_id)
                    self._shape_list.addItem(item)
                    if shape.shape_id == selected:
                        self._shape_list.setCurrentItem(item)
                self._footer.setText(
                    f"total: {out.stops} stops · {_seconds(out.seconds)}"
                    f" · budget {_seconds(out.budget_s)} · {record.state}"
                )
                self._label_edit.setText(record.label)
                self._cycles_spin.setValue(record.cycles)
                self._schedule_combo.setCurrentText(record.schedule)
                self._budget_spin.setValue(record.max_exposure_s)
                self._blank_check.setChecked(record.blank_between)
                self._sync_editor(record.shape(selected) if selected else None)
            self._sync_record_fields()
        finally:
            self._syncing = False
        self._sync_run_buttons()

    def _sync_editor(self, shape: Shape | None) -> None:
        """One editor for every kind: the rows a kind has no use for go dead.

        There is one dwell, whatever the shape — the time the beam spends on
        one place — and only its label changes, because for a region that
        place is a pixel.
        """
        live = shape is not None and self._record_editable
        for widget in (
            self._dwell_spin,
            self._pitch_spin,
            self._passes_spin,
            self._scan_type,
            self._angle_spin,
            self._closed_check,
        ):
            widget.setEnabled(live)
        if shape is None:
            self._dwell_label.setText("Dwell")
            return
        region = shape.kind == "region"
        self._dwell_label.setText("Pixel dwell" if region else "Dwell")
        self._dwell_spin.setValue(shape.dwell_s * 1e6)
        self._pitch_spin.setValue(shape.pitch_m * 1e9)
        self._passes_spin.setValue(shape.passes)
        self._scan_type.setCurrentText(shape.scan_type)
        self._angle_spin.setValue(math.degrees(shape.angle_rad))
        self._closed_check.setChecked(shape.closed)
        self._closed_check.setEnabled(live and shape.kind == "path")
        # A region on the frame's axes is drawn by the scan generator, which
        # rasters — there is no serpentine to choose. The choice is real only
        # for a turned region, which the driver parks over row by row.
        scanned = region and axis_aligned_angle(shape.angle_rad)
        self._scan_type.setEnabled(live and region and not scanned)
        self._scan_type.setToolTip(
            "hardware scans raster; serpentine applies to parked regions"
            if scanned
            else "How the beam walks a turned region's pixel grid: "
            "serpentine reverses alternate rows, raster restarts each one."
        )
        self._angle_spin.setEnabled(live and region)
        self._pitch_spin.setEnabled(live and shape.kind in ("path", "region"))

    def _sync_run_buttons(self) -> None:
        """Every action button, decided together: drawing state, then the record."""
        bound = self._drawing_enabled and self._record is not None
        editable = bound and self._record_editable
        ready = editable and bool(self._record.shapes)
        self._run_button.setEnabled(ready)
        self._preview_button.setEnabled(ready)
        # A finished record still earns a follow-up frame — that is the whole
        # point of a before/after — so the comparison outlives the lock.
        self._comparison_button.setEnabled(bound)
        # The preview reads a record; it does not edit one, so a finished
        # record still plays. It stops at the column: nothing to play while a
        # run owns the beam, which is what ``bound`` already says.
        self._play_button.setEnabled(bound and bool(self._record.shapes))
        self._undo_button.setEnabled(editable)
        self._delete_button.setEnabled(editable)
        for button in self._tools.values():
            button.setEnabled(editable)

    def _sync_record_fields(self) -> None:
        """Record-level fields edit a draft; with none shown, or a run behind
        it, they are dead."""
        for widget in (
            self._label_edit,
            self._cycles_spin,
            self._schedule_combo,
            self._budget_spin,
            self._blank_check,
        ):
            widget.setEnabled(self._record_editable)

    def _emit_shape(self, update: dict[str, Any]) -> None:
        if self._syncing or self._selected is None:
            return
        self.shape_params_changed.emit(self._selected, update)

    def _emit_record(self, update: dict[str, Any]) -> None:
        if self._syncing or self._record is None:
            return
        self.record_params_changed.emit(update)

    def _on_shape_row(self, row: int) -> None:
        if self._syncing or row < 0:
            return
        item = self._shape_list.item(row)
        shape_id = item.data(Qt.ItemDataRole.UserRole)
        self._selected = shape_id
        if self._record is not None:
            self._syncing = True
            try:
                self._sync_editor(self._record.shape(shape_id))
            finally:
                self._syncing = False
        self.shape_selected.emit(shape_id)

    # -- records list ----------------------------------------------------------

    def show_records(self, records: Sequence[EngineeringRecord], current: str | None) -> None:
        self._records = list(records)
        self._syncing = True
        try:
            self._record_list.clear()
            for record in self._records:
                label = record.label or "(unlabelled)"
                text = (
                    f"{label} · {record.state} · {len(record.shapes)} shapes"
                    f" · {record.schedule} · {record.reference.key}"
                )
                item = QListWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, record.record_id)
                self._record_list.addItem(item)
                if record.record_id == current:
                    self._record_list.setCurrentItem(item)
        finally:
            self._syncing = False

    def _current_record_id(self) -> str | None:
        item = self._record_list.currentItem()
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    def _on_record_row(self, row: int) -> None:
        if self._syncing or row < 0:
            return
        self.record_selected.emit(self._record_list.item(row).data(Qt.ItemDataRole.UserRole))

    def _on_open_reference(self) -> None:
        record_id = self._current_record_id()
        if record_id is not None:
            self.open_reference_requested.emit(record_id)

    def _on_open_witness(self) -> None:
        record_id = self._current_record_id()
        if record_id is not None:
            self.open_witness_requested.emit(record_id, 0)

    def _on_delete_record(self) -> None:
        record_id = self._current_record_id()
        if record_id is not None:
            self.delete_record_requested.emit(record_id)

    # -- status / preview / theme --------------------------------------------

    def show_status(self, text: str) -> None:
        self._status.setText(text)

    def show_preview(self, outline: dict[str, Any]) -> None:
        parks = outline.get("parks", 0)
        seconds = outline.get("exposure_s", 0.0)
        self._status.setText(f"preview: {parks} parks · {_seconds(float(seconds))} of beam")

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        p = palette(dark)
        self.setStyleSheet(
            f"QToolButton {{ padding: 2px 8px; border: 1px solid {p.line}; border-radius: 3px; }}"
            f" QToolButton:checked {{ border-color: {p.active}; color: {p.active}; }}"
            f" QToolButton:disabled {{ color: {p.line}; }}"
        )


__all__ = ["EngineeringPanel"]
