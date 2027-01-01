"""Twin ▸ Load sample…: the fields of a SampleSpec, and nothing the twin cannot take.

The operator sees degrees and a plain fraction; the spec that leaves this
dialog is SI and radians, converted once at the edge. Fields no world in this
dialog owns — the carrier, the mount offset, the nanoparticle count — are
carried across from the sample currently on the stage rather than silently
reset to their defaults.

The kind list is the twin's, not the schema's: an analytic twin draws four
worlds and a wave twin builds seven. A kind the configured physics has no
renderer for would be refused on Ok, and the operator would see the same lattice
on the next frame with only a status-bar line to say why. So the dialog lists
what this twin can take and says where the rest live.

A bilayer's angle is not a number to type. The twin tiles a periodic cell,
so a twist is one of the commensurate (m, n) cells
(``physics.wave.structure.commensurate_angles``) and the dialog offers those
— by angle, with the family, the moiré period and the atom count, which is
the cost. The Rotation field is a different thing: it turns the whole stack,
not the layers against each other.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import get_args

from pydantic import ValidationError
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import ANALYTIC_SAMPLES, ATOMIC_SAMPLES, SampleKind, SampleSpec, TMDName
from ..physics.wave.structure import TMD, commensurate_angles

#: Read off the model rather than hand-copied, so a world added to SampleKind
#: reaches the operator without a second edit here.
_KINDS = get_args(SampleKind)


def kinds_for(physics: str | None) -> tuple[str, ...]:
    """The kinds a twin rendering with ``physics`` can put on its stage, in schema order.

    The rule is the twin's own — ``TwinMicroscope.load_sample`` refuses by it,
    and the config validators do before that: 'analytic' draws
    ``ANALYTIC_SAMPLES``, 'wave' builds ``ATOMIC_SAMPLES``. ``None`` is a
    backend that has not said, and lists everything.
    """
    if physics is None:
        return _KINDS
    allowed = ATOMIC_SAMPLES if physics == "wave" else ANALYTIC_SAMPLES
    return tuple(kind for kind in _KINDS if kind in allowed)


_TMDS = get_args(TMDName)
#: How far up the commensurate table the dialog goes. (8, 7) is 4.41° on a
#: 41 Å cell of 2028 atoms — already tens of seconds of S-matrix; the
#: smaller angles beyond it are HPC work (structure.commensurate_angles).
_MAX_TWIST_INDEX = 8


def twist_rows(bottom: str, current: tuple[int, int]) -> list[tuple[int, int]]:
    """The (m, n) cells the twist combo lists, by angle, ``current`` among them.

    A twist loaded by another door — the service takes any coprime pair —
    may lie past the table; it is inserted so the dialog opens on what is
    on the stage rather than on the nearest row to it.
    """
    rows = [(m, n) for m, n, _theta, _period in commensurate_angles(_MAX_TWIST_INDEX)]
    if current not in rows:
        rows.append(current)
        rows.sort(key=lambda mn: twist_angle_rad(*mn))
    return rows


def twist_angle_rad(m: int, n: int) -> float:
    cells = m * m + m * n + n * n
    return math.acos(max(-1.0, min(1.0, (m * m + 4 * m * n + n * n) / (2.0 * cells))))


def twist_label(m: int, n: int, bottom: str) -> str:
    """'(3, 2)  13.17° R · moiré 13.8 Å · 228 atoms' — the angle, and what it costs."""
    theta = twist_angle_rad(m, n)
    cells = m * m + m * n + n * n
    phi = min(theta, math.radians(60.0) - theta)
    beat_a = TMD[bottom].a_a / (2.0 * math.sin(phi / 2.0))
    family = "R" if theta < math.radians(30.0) else "H"
    # Twelve atoms per coincidence cell: two layers of three, on the
    # rectangular setting that holds two cells (structure.twisted_bilayer).
    return f"({m}, {n})  {math.degrees(theta):.2f}° {family} · moiré {beat_a:.1f} Å · {12 * cells} atoms"


class LoadSampleDialog(QDialog):
    """Kind, seed, rotation (or drawn from the seed), vacancies, supercell, file.

    And, for a bilayer, the two layers, the commensurate twist and the
    stacking; the rows a kind does not read are greyed while it is chosen.
    """

    def __init__(
        self, *, current: SampleSpec, physics: str | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load sample")
        self._current = current
        self._physics = physics
        self.kind_combo = QComboBox()
        kinds = kinds_for(physics)
        self.kind_combo.addItems(list(kinds))
        self.kind_combo.setCurrentText(current.kind)
        self.physics_note = QLabel(_physics_note(physics, kinds))
        self.physics_note.setWordWrap(True)
        self.physics_note.setVisible(physics is not None)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2**31 - 1)
        self.seed_spin.setValue(current.seed)
        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setDecimals(2)
        self.rotation_spin.setSuffix(" °")
        self.draw_rotation_check = QCheckBox("draw from the seed")
        if current.rotation_rad is None:
            self.draw_rotation_check.setChecked(True)
        else:
            self.rotation_spin.setValue(math.degrees(current.rotation_rad))
        # What the spin box actually shows after rounding to its two decimals:
        # the handle on "the operator has not touched this field" below.
        self._rotation_shown_deg = self.rotation_spin.value()
        self.draw_rotation_check.toggled.connect(
            lambda on: self.rotation_spin.setEnabled(
                not on and self.kind_combo.currentText() in self._only_for[self.rotation_spin]
            )
        )
        self.rotation_spin.setDisabled(self.draw_rotation_check.isChecked())
        self.vacancy_spin = QDoubleSpinBox()
        self.vacancy_spin.setRange(0.0, 0.2)
        self.vacancy_spin.setDecimals(4)
        self.vacancy_spin.setSingleStep(0.005)
        self.vacancy_spin.setValue(current.vacancy_fraction)
        # As for the rotation below: what four decimals actually show, so an
        # untouched field hands back the spec's own fraction rather than a
        # requantised one (0.012345 would come back 0.0123).
        self._vacancy_shown = self.vacancy_spin.value()
        self.repeats_x = QSpinBox()
        self.repeats_y = QSpinBox()
        for spin, value in (
            (self.repeats_x, current.repeats[0]),
            (self.repeats_y, current.repeats[1]),
        ):
            spin.setRange(1, 64)
            spin.setValue(value)
        self.path_edit = QLineEdit("" if current.path is None else str(current.path))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        rotation_row = QHBoxLayout()
        rotation_row.addWidget(self.rotation_spin, 1)
        rotation_row.addWidget(self.draw_rotation_check)
        repeats_row = QHBoxLayout()
        repeats_row.addWidget(self.repeats_x)
        repeats_row.addWidget(self.repeats_y)
        path_row = QHBoxLayout()
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(browse)
        # -- bilayer: layers, twist, stacking ---------------------------------
        self.bottom_combo = QComboBox()
        self.top_combo = QComboBox()
        for combo, layer in (
            (self.bottom_combo, current.layers[0]),
            (self.top_combo, current.layers[1]),
        ):
            combo.addItems(list(_TMDS))
            combo.setCurrentText(layer)
        self.twist_combo = QComboBox()
        self._twist_rows = twist_rows(current.layers[0], current.twist)
        self._fill_twist_combo(select=current.twist)
        self.bottom_combo.currentTextChanged.connect(lambda _t: self._fill_twist_combo())
        self.stacking_combo = QComboBox()
        self.stacking_combo.addItems(["AA", "AB"])
        self.stacking_combo.setCurrentText(current.stacking)
        layers_row = QHBoxLayout()
        layers_row.addWidget(self.bottom_combo)
        layers_row.addWidget(self.top_combo)
        form = QFormLayout()
        form.addRow(self.physics_note)
        form.addRow("Kind", self.kind_combo)
        form.addRow("Seed", self.seed_spin)
        form.addRow("Rotation", rotation_row)
        form.addRow("Vacancies", self.vacancy_spin)
        form.addRow("Supercell", repeats_row)
        form.addRow("File (kind: file)", path_row)
        form.addRow("Layers (bilayer)", layers_row)
        form.addRow("Twist (bilayer)", self.twist_combo)
        form.addRow("Stacking (bilayer)", self.stacking_combo)
        # Which rows a kind reads (twin_samples.AtomicSample and
        # TwinMicroscope._build_sample) — the rest are greyed, not hidden, so
        # the form keeps its shape and the operator can see what a kind
        # ignores. The analytic MoS2 grain draws its rotation from the seed
        # and tiles no supercell, so under that physics those rows are off
        # for it too; a physics the dialog was not told leaves them on.
        wave_only = physics == "analytic"
        atomic = frozenset(ATOMIC_SAMPLES)
        self._browse_button = browse
        self._only_for: dict[QWidget, frozenset[str]] = {
            self.vacancy_spin: frozenset(_TMDS),
            self.repeats_x: frozenset() if wave_only else atomic - {"bilayer"},
            self.repeats_y: frozenset() if wave_only else atomic - {"bilayer"},
            self.rotation_spin: frozenset() if wave_only else atomic,
            self.draw_rotation_check: frozenset() if wave_only else atomic,
            self.path_edit: frozenset({"file"}),
            browse: frozenset({"file"}),
            self.bottom_combo: frozenset({"bilayer"}),
            self.top_combo: frozenset({"bilayer"}),
            self.twist_combo: frozenset({"bilayer"}),
            self.stacking_combo: frozenset({"bilayer"}),
        }
        self.kind_combo.currentTextChanged.connect(self._follow_kind)
        self._follow_kind(self.kind_combo.currentText())
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def _fill_twist_combo(self, select: tuple[int, int] | None = None) -> None:
        """(Re)label the twist rows for the bottom layer's lattice constant, keeping the choice."""
        chosen = select if select is not None else self.twist()
        bottom = self.bottom_combo.currentText()
        self.twist_combo.blockSignals(True)
        try:
            self.twist_combo.clear()
            for m, n in self._twist_rows:
                self.twist_combo.addItem(twist_label(m, n, bottom), (m, n))
            self.twist_combo.setCurrentIndex(self._twist_rows.index(chosen))
        finally:
            self.twist_combo.blockSignals(False)

    def twist(self) -> tuple[int, int]:
        m, n = self.twist_combo.currentData()
        return (int(m), int(n))

    def _follow_kind(self, kind: str) -> None:
        """Grey the rows ``kind`` does not read; a greyed row still hands back its value."""
        for widget, kinds in self._only_for.items():
            widget.setEnabled(kind in kinds)
        # The rotation spin answers to two things: the kind, and "drawn from the seed".
        if self.rotation_spin.isEnabled():
            self.rotation_spin.setEnabled(not self.draw_rotation_check.isChecked())

    def _browse(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Extended XYZ file", "", "XYZ (*.xyz);;All (*)"
        )
        if chosen:
            self.path_edit.setText(chosen)

    def _vacancy_fraction(self) -> float:
        """The vacancy fraction: the spec's own while the field is untouched."""
        value = self.vacancy_spin.value()
        return self._current.vacancy_fraction if value == self._vacancy_shown else value

    def _rotation_rad(self) -> float | None:
        """The rotation in radians, or None for "drawn from the seed".

        Two decimals of a degree do not survive the trip back into radians:
        0.2 rad shows as 11.46°, which reads back as 0.20001 rad. A field the
        operator never touched must hand back exactly the angle that was
        loaded, so an unmoved spin box returns the spec's own value.
        """
        if self.draw_rotation_check.isChecked():
            return None
        degrees = self.rotation_spin.value()
        if self._current.rotation_rad is not None and degrees == self._rotation_shown_deg:
            return self._current.rotation_rad
        return math.radians(degrees)

    def accept(self) -> None:
        """Refuse to close on a spec no world can take, and say why.

        The operator finds out before the form is gone; the console's own
        ``except ValueError`` around ``values()`` stays as the backstop.
        """
        try:
            self.values()
        except ValueError as exc:
            QMessageBox.warning(self, "Load sample", str(exc))
            return
        super().accept()

    def values(self) -> SampleSpec:
        """The spec these fields describe; raises ValueError on one no world can take."""
        path = self.path_edit.text().strip()
        fields = self._current.model_dump()
        fields.update(
            kind=self.kind_combo.currentText(),
            seed=self.seed_spin.value(),
            rotation_rad=self._rotation_rad(),
            vacancy_fraction=self._vacancy_fraction(),
            repeats=(self.repeats_x.value(), self.repeats_y.value()),
            path=Path(path).expanduser() if path else None,
            layers=(self.bottom_combo.currentText(), self.top_combo.currentText()),
            twist=self.twist(),
            stacking=self.stacking_combo.currentText(),
        )
        try:
            return SampleSpec(**fields)
        except ValidationError as exc:
            # The caller puts this in the status bar, one line wide: the
            # validator's own sentence, not pydantic's multi-line report.
            said = [str(error["msg"]).removeprefix("Value error, ") for error in exc.errors()]
            raise ValueError("; ".join(said)) from exc


def _physics_note(physics: str | None, kinds: tuple[str, ...]) -> str:
    """One line on what this twin draws and where the other kinds are."""
    if physics is None:
        return ""
    elsewhere = [kind for kind in _KINDS if kind not in kinds]
    other = "analytic" if physics == "wave" else "wave"
    note = f"This twin renders with physics {physics!r}, which draws the kinds listed."
    if elsewhere:
        note += f" For {', '.join(elsewhere)} open a site config with physics: {other}."
    return note


__all__ = ["LoadSampleDialog", "kinds_for"]
