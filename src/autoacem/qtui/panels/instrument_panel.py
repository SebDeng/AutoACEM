"""Manual instrument-control dock: the console's hands on the column.

Reads and writes live instrument state (optics, stage, beam, corrector)
through the Microscope surface in human units — the same values, the same
audit event stream, and the same validation as every recipe. Three rules
shape it:

- **Single owner**: while a recipe run holds the instrument (RunManager's
  worker thread), every control here is locked. The adapters are not
  thread-safe and the mutual-exclusion red line (DESIGN §4.0) applies to
  humans too.
- **Capability-gated**: the corrector group probes the string-control seam
  (``get_control_value``) per control and only shows what the backend
  speaks — the twin/hybrid speak CEOS names; a bare AutoScript column does
  not (its metric corrector is Sherpa, a future CeosAdapter).
- **Round-trip aware**: values are read once at build, after every run, and
  on the explicit Sync button (which drops the adapter's write-through cache
  via ``refresh_state`` — the seam for "someone touched the column on the
  vendor UI"). No polling loop ever spins against the wire.

The optical mode is displayed but deliberately not switchable here: a
STEM<->TEM round trip walks the aberrations, so mode changes stay an
engine-level act declared by recipes.

Detectors, by contrast, go in and out with one click and no confirmation:
the STEM detectors may be in the beam together, at the cost of their shadowing
each other.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...errors import AutoAcemError
from ...instrument.microscope import DETECTOR_INSERTED, DETECTOR_RETRACTED, Microscope
from ...instrument.types import OpticalMode, StagePosition
from ..forms import UNIT_FACTOR
from ..quantity import UnitSpinBox
from ..theme import palette

#: Corrector/deflector controls the dock offers, probed against the backend:
#: (control name, row label, display unit, single step, decimals). "C1" is
#: deliberately absent — it aliases defocus, which the Optics group owns.
#: name, label, unit, step, decimals, low, high — bounds in DISPLAY units.
#: Manual corrector work is low-order touch-up at the nm scale, and
#: the twin clamps beam tilt at 50 mrad; a corrector row offering +/-1 mm would
#: offer a number nobody would ever mean. Beam shift is the manual
#: re-centre of the resting probe (``set_beam_shift``, DESIGN §3.12 — not a
#: timed park): ±5 µm is the shipped ``beam_shift_max_m`` reach of twin and
#: AutoScript alike, at nm display resolution; correct it with the reach
#: measured on your column.
_CORRECTOR_CONTROLS: tuple[tuple[str, str, str, float, int, float, float], ...] = (
    ("A1.x", "A1 x", "nm", 0.5, 2, -1000.0, 1000.0),
    ("A1.y", "A1 y", "nm", 0.5, 2, -1000.0, 1000.0),
    ("B2.x", "B2 x", "nm", 5.0, 1, -10000.0, 10000.0),
    ("B2.y", "B2 y", "nm", 5.0, 1, -10000.0, 10000.0),
    ("A2.x", "A2 x", "nm", 5.0, 1, -10000.0, 10000.0),
    ("A2.y", "A2 y", "nm", 5.0, 1, -10000.0, 10000.0),
    ("beam_tilt.x", "Beam tilt x", "mrad", 0.1, 3, -50.0, 50.0),
    ("beam_tilt.y", "Beam tilt y", "mrad", 0.1, 3, -50.0, 50.0),
    ("beam_shift.x", "Beam shift x", "um", 0.01, 3, -5.0, 5.0),
    ("beam_shift.y", "Beam shift y", "um", 0.01, 3, -5.0, 5.0),
)

#: Stage rows: (axis attribute, row label, display unit, step, decimals).
#: 4 decimals in µm = 0.1 nm display resolution, so a typed "5 nm" nudge
#: (0.0050 µm) survives the round trip through the display unit.
#: axis, label, unit, step, decimals, low, high — the last two in DISPLAY
#: units, and they are travel limits, not cosmetics.
#:
#: This dock is the one path to the column driven directly by a human, so the
#: plans layer's rule "bounds are checked before the wire" has to be kept here
#: as well, not left to the vendor software. Without a bound, typing 70 into
#: Alpha issues one absolute_move commanding 70 degrees, with a holder in the
#: column.
#:
#: The linear travel is deliberately conservative. Set every row to what your
#: stage and holder are rated for.
_STAGE_AXES: tuple[tuple[str, str, str, float, int, float, float], ...] = (
    ("x", "X", "um", 0.1, 4, -1000.0, 1000.0),
    ("y", "Y", "um", 0.1, 4, -1000.0, 1000.0),
    ("z", "Z", "um", 0.1, 4, -375.0, 375.0),
    ("alpha", "Alpha", "deg", 0.5, 2, -35.0, 35.0),
    ("beta", "Beta", "deg", 0.5, 2, -30.0, 30.0),
)

_MODE_TOOLTIP = (
    "Optical mode is engine-owned: recipes declare their mode and the engine "
    "switches explicitly. A manual STEM/TEM round trip walks the aberrations, "
    "so there is no switch here."
)
_SYNC_TOOLTIP = (
    "Drop the adapter's state cache and re-read every value from the column — "
    "use after operating the instrument on the vendor UI."
)
_LOCKED_MESSAGE = "Run in progress — controls locked"
#: A typed value is NOT in the column until Enter or leaving the field
#: commits it (UnitSpinBox: keyboard tracking is off, so a half-typed "5" of
#: "50" never reaches hardware). The rule is right and it is invisible: a
#: corrector value typed during a live view changes nothing in the frames until
#: the field loses focus, which looks like a corrector that does not answer. So
#: a field being typed into says so, in colour and in the status line.
_PENDING_MESSAGE = "{label}: typed, not written yet — Enter or leaving the field writes it"
_LIVE_TOOLTIP = (
    "Free-running scan, like the vendor's live view. The scan generator is "
    "exclusive, so no recipe can acquire while this is on — starting a run "
    "stops it automatically."
)


class InstrumentPanel(QWidget):
    """Live instrument state in human units, locked while a run owns it."""

    #: Emitted when the operator asks for live view on (True) or off (False).
    live_view_requested = Signal(bool)

    #: Emitted after a sync that fully succeeded. The Column Board listens:
    #: one refresh act reads the dock first (which drops the adapter cache)
    #: and the board behind it, so the Sync button refreshes both.
    synced = Signal()

    def __init__(self, microscope: Microscope, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mic = microscope
        self._updating = False  # guards commits during programmatic updates
        #: Human name per spin box, for the out-of-range report.
        self._spin_labels: dict[QDoubleSpinBox, str] = {}
        #: Spin boxes whose live value the control's range cannot hold.
        self._out_of_range: dict[QDoubleSpinBox, str] = {}
        self._running = False
        self._dark = False
        self._status_role = "idle"  # idle | locked | error | pending
        #: Spin boxes the operator is typing into, whose text is ahead of the column.
        self._pending: set[QDoubleSpinBox] = set()

        layout = QVBoxLayout(self)

        # -- Optics -----------------------------------------------------------
        optics = QGroupBox("Optics")
        optics_form = QFormLayout(optics)
        self._mode_label = QLabel("—")
        self._mode_label.setToolTip(_MODE_TOOLTIP)
        optics_form.addRow("Mode", self._mode_label)
        # FOV displays in µm at survey scale and nm at high magnification —
        # "40 nm", never "0.0400 µm" — so its unit is value-adaptive; typed
        # input may carry its own unit ("150 nm" while the field shows µm).
        self._fov = UnitSpinBox("um")
        self._fov.setDecimals(3)
        self._fov.setRange(1e-3, 1000.0)
        self._fov.setSingleStep(0.1)
        self._fov.valueChanged.connect(self._on_fov_committed)
        optics_form.addRow("Field of view", self._fov)
        # +/-100 um, matching the twin's own |defocus| cap. The old +/-1e6 nm
        # was +/-1 mm, a number no column accepts and no operator means.
        self._defocus = self._make_spin(
            "nm", step=10.0, decimals=1, low=-1e5, high=1e5,
            setter=self._mic.set_defocus, getter=self._mic.get_defocus,
        )
        self._spin_labels[self._defocus] = "Defocus"
        optics_form.addRow("Defocus", self._defocus)
        layout.addWidget(optics)

        # -- Stage ------------------------------------------------------------
        stage_box = QGroupBox("Stage")
        stage_form = QFormLayout(stage_box)
        self._stage_spins: dict[str, tuple[QDoubleSpinBox, str]] = {}
        for axis, label, unit, step, decimals, low, high in _STAGE_AXES:
            spin = self._make_spin(
                unit, step=step, decimals=decimals, low=low, high=high,
                setter=self._stage_setter(axis), getter=self._stage_getter(axis),
            )
            self._stage_spins[axis] = (spin, unit)
            self._spin_labels[spin] = label
            stage_form.addRow(label, spin)
        layout.addWidget(stage_box)

        # -- Beam -------------------------------------------------------------
        beam_box = QGroupBox("Beam")
        beam_form = QFormLayout(beam_box)
        self._blank_check = QCheckBox("Blanked")
        self._blank_check.toggled.connect(self._on_blank_toggled)
        beam_form.addRow("Blanker", self._blank_check)
        layout.addWidget(beam_box)

        # -- Detectors (capability-gated) -------------------------------------
        #: name -> (state label, the one button that moves it)
        self._detector_rows: dict[str, tuple[QLabel, QPushButton]] = {}
        detectors_box = QGroupBox("Detectors")
        detectors_form = QFormLayout(detectors_box)
        for name in self._insertable_detectors():
            state = QLabel("—")
            button = QPushButton("Insert")
            button.clicked.connect(lambda _checked=False, n=name: self._on_detector_clicked(n))
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(state, 1)
            row_layout.addWidget(button)
            self._detector_rows[name] = (state, button)
            detectors_form.addRow(name, row)
        if self._detector_rows:
            layout.addWidget(detectors_box)
        else:
            detectors_box.deleteLater()

        # -- Corrector (capability-gated) -------------------------------------
        self._controls: dict[str, tuple[QDoubleSpinBox, str]] = {}
        corrector = QGroupBox("Corrector")
        corrector_form = QFormLayout(corrector)
        for name, label, unit, step, decimals, low, high in _CORRECTOR_CONTROLS:
            try:
                self._mic.get_control_value(name)
            except AutoAcemError:
                continue  # backend does not speak this control
            spin = self._make_spin(
                unit, step=step, decimals=decimals, low=low, high=high,
                setter=self._control_setter(name), getter=self._control_getter(name),
            )
            self._controls[name] = (spin, unit)
            self._spin_labels[spin] = label
            corrector_form.addRow(label, spin)
        if self._controls:
            layout.addWidget(corrector)
        else:
            corrector.deleteLater()

        # -- Live view --------------------------------------------------------
        self._live_button = QPushButton("Start live view")
        self._live_button.setCheckable(True)
        self._live_button.setToolTip(_LIVE_TOOLTIP)
        self._live_button.toggled.connect(self._on_live_toggled)
        layout.addWidget(self._live_button)

        # -- Sync + status ----------------------------------------------------
        self._sync_button = QPushButton("Sync from column")
        self._sync_button.setToolTip(_SYNC_TOOLTIP)
        self._sync_button.clicked.connect(self.sync)
        layout.addWidget(self._sync_button)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self._status)
        layout.addStretch(1)

        self._lockable: tuple[QWidget, ...] = (
            self._fov,
            self._defocus,
            *(spin for spin, _unit in self._stage_spins.values()),
            self._blank_check,
            *(button for _state, button in self._detector_rows.values()),
            *(spin for spin, _unit in self._controls.values()),
            self._sync_button,
            self._live_button,
        )

        self._apply_status_style()
        self.sync()

    def declared_stage_limits(self) -> dict[str, tuple[float, float]]:
        """This dock's travel limits, in SI, keyed by axis.

        Published so the Column Board judges the stage by the same numbers the
        manual controls enforce. If the two ever disagree, the board would tell
        an operator a stage position is fine while the row for it sits
        disabled — so there is one source, and it is here.
        """
        return {
            axis: (low * UNIT_FACTOR[unit], high * UNIT_FACTOR[unit])
            for axis, _label, unit, _step, _decimals, low, high in _STAGE_AXES
        }

    @property
    def live_mode(self) -> OpticalMode | None:
        """The optical mode as of the last successful sync, or None.

        Read from the label the dock already maintains rather than the wire:
        the console needs it to warn before a run switches modes, and that
        warning must not cost a round trip on every click of Run.
        """
        text = self._mode_label.text().strip().lower()
        for mode in OpticalMode:
            if mode.value == text:
                return mode
        return None

    # -- widget builders -----------------------------------------------------

    def _make_spin(
        self,
        unit: str,
        *,
        step: float,
        decimals: int,
        low: float,
        high: float,
        setter: Callable[[float], None],
        getter: Callable[[], float | None],
    ) -> QDoubleSpinBox:
        # UnitSpinBox: arrow steps commit immediately (knob feel); typed
        # edits commit on Enter/focus-out and may carry an explicit unit of
        # the same family ("50 nm" into a µm field, "5 mrad" into degrees).
        spin = UnitSpinBox(unit)
        spin.setDecimals(decimals)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.valueChanged.connect(lambda _v: self._commit(spin, unit, setter, getter))
        # textEdited is the operator's keystrokes only — never setValue, never
        # a sync — and editingFinished is the Enter/focus-out that commits
        # (or, for a retyped identical value, commits nothing): the pending
        # mark lives exactly between the two.
        spin.lineEdit().textEdited.connect(lambda _t: self._mark_pending(spin, True))
        spin.editingFinished.connect(lambda: self._mark_pending(spin, False))
        return spin

    def _mark_pending(self, spin: QDoubleSpinBox, pending: bool) -> None:
        """Show that ``spin``'s text is ahead of the column, or that it no longer is."""
        if pending:
            self._pending.add(spin)
            self._show_status(
                _PENDING_MESSAGE.format(label=self._spin_labels.get(spin, "field")),
                role="pending",
            )
        else:
            self._pending.discard(spin)
            if self._status_role == "pending" and not self._pending:
                self._show_status("", role="idle")
        self._apply_pending_style(spin)

    def _apply_pending_style(self, spin: QDoubleSpinBox) -> None:
        colour = palette(self._dark).busy
        spin.setStyleSheet(f"border: 1px solid {colour};" if spin in self._pending else "")

    def _insertable_detectors(self) -> list[str]:
        """The detectors this backend can report in or out, or none at all.

        One probe read decides the whole group, as one ``get_control_value``
        per name decides the corrector's: a backend without the read shows no
        buttons rather than buttons that can only fail.
        """
        try:
            names = list(self._mic.list_stem_detectors())
            if names:
                self._mic.get_detector_insertion(names[0])
        except AutoAcemError:
            return []
        return names

    def _stage_setter(self, axis: str) -> Callable[[float], None]:
        def setter(value_si: float) -> None:
            self._mic.move_stage(StagePosition(**{axis: value_si}))

        return setter

    def _stage_getter(self, axis: str) -> Callable[[], float | None]:
        def getter() -> float | None:
            return getattr(self._mic.get_stage(), axis)

        return getter

    def _control_setter(self, name: str) -> Callable[[float], None]:
        def setter(value_si: float) -> None:
            self._mic.set_control_value(name, value_si)

        return setter

    def _control_getter(self, name: str) -> Callable[[], float]:
        def getter() -> float:
            return self._mic.get_control_value(name)

        return getter

    # -- commits -------------------------------------------------------------

    def _commit(
        self,
        spin: QDoubleSpinBox,
        unit: str,
        setter: Callable[[float], None],
        getter: Callable[[], float | None],
    ) -> None:
        # The _running guard is not redundant with setEnabled: locking steals
        # focus, and QAbstractSpinBox flushes a pending typed edit through
        # valueChanged on focus-out — that flush must never reach the adapter
        # once the run's worker thread owns it.
        if self._updating or self._running:
            return
        try:
            setter(spin.value() * UNIT_FACTOR[unit])
            applied = getter()
        except AutoAcemError as exc:
            self._show_status(str(exc), role="error")
            self._safe_resync()  # put the refused value back to the live one
            return
        # Backends may silently clamp (the twin caps beam tilt at ±50 mrad):
        # display what the column actually holds, never the request.
        if applied is not None:
            self._updating = True
            try:
                self._set_spin(spin, float(applied), unit)
            finally:
                self._updating = False
        if self._status_role == "error":
            self._show_status("", role="idle")

    def _on_fov_committed(self, _value: float) -> None:
        if self._updating or self._running:
            return
        try:
            self._mic.set_field_of_view(
                self._fov.value() * UNIT_FACTOR[self._fov.display_unit]
            )
        except AutoAcemError as exc:
            self._show_status(str(exc), role="error")
            self._safe_resync()
        else:
            # The display may flip µm<->nm at the 1 µm boundary.
            self._apply_fov_display(self._mic.get_field_of_view())
            if self._status_role == "error":
                self._show_status("", role="idle")

    def _apply_fov_display(self, value_si: float) -> None:
        unit = "um" if value_si >= 1e-6 else "nm"
        was_updating = self._updating
        self._updating = True  # range/suffix changes must not re-commit
        try:
            if unit != self._fov.display_unit:
                if unit == "um":
                    self._fov.set_display_unit(
                        "um", decimals=3, step=0.1, low=1e-3, high=1000.0
                    )
                else:
                    self._fov.set_display_unit(
                        "nm", decimals=1, step=1.0, low=1.0, high=1e6
                    )
            self._fov.setValue(value_si / UNIT_FACTOR[unit])
        finally:
            self._updating = was_updating

    def _on_detector_clicked(self, name: str) -> None:
        """Move one detector the other way, then re-read everything.

        The move takes seconds on a real column and runs on this thread like
        every other command here, so the cursor says so. The full sync after
        it is what re-reads the row and, through ``synced``, the Column Board
        behind it.
        """
        if self._updating or self._running:
            return
        state, _button = self._detector_rows[name]
        inserting = state.text() != DETECTOR_INSERTED
        self._show_status(
            f"{'Inserting' if inserting else 'Retracting'} {name}…", role="locked"
        )
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._mic.set_detector_inserted(name, inserting)
        except AutoAcemError as exc:
            self._show_status(str(exc), role="error")
            self._safe_resync()
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.sync()

    def _show_detector(self, name: str, word: str) -> None:
        state, button = self._detector_rows[name]
        state.setText(word)
        movable = word in (DETECTOR_INSERTED, DETECTOR_RETRACTED)
        button.setText("Retract" if word == DETECTOR_INSERTED else "Insert")
        button.setEnabled(movable and not self._running)
        button.setToolTip(
            ""
            if movable
            else f"{name} reads {word!r}, neither in nor out — Sync again once it settles"
        )

    def _on_blank_toggled(self, checked: bool) -> None:
        if self._updating or self._running:
            return
        try:
            if checked:
                self._mic.blank_beam()
            else:
                self._mic.unblank_beam()
        except AutoAcemError as exc:
            self._show_status(str(exc), role="error")
            self._safe_resync()

    # -- sync ----------------------------------------------------------------

    def sync(self) -> None:
        """Drop any adapter-side cache and re-read every displayed value.

        A fully successful re-read is the ONLY unlock path: on failure the
        controls stay locked (except Sync itself, the retry handle) so a
        stale display can never be committed back into the column.
        """
        try:
            self._refresh_and_read()
        except AutoAcemError as exc:
            self._lock_stale_controls()
            self._show_status(
                f"sync failed: {exc} — controls locked until a sync succeeds",
                role="error",
            )
        else:
            self.synced.emit()
            if self._out_of_range:
                # Not an error: the read succeeded. It means the declared
                # limits are wrong for this instrument, which is a fact for
                # the operator, not a fault.
                names = ", ".join(sorted(self._out_of_range.values()))
                self._show_status(
                    f"outside the range this console allows: {names} — "
                    "those controls are disabled because the value shown is "
                    "clamped",
                    role="error",
                )
            elif not self._running:
                self._show_status("", role="idle")

    def _on_live_toggled(self, checked: bool) -> None:
        self._live_button.setText("Stop live view" if checked else "Start live view")
        self.live_view_requested.emit(checked)

    def set_live_view_active(self, active: bool) -> None:
        """Reflect the real live-view state, without re-emitting the request.

        The console is the authority: it may refuse to start one, or stop one
        on its own when a run begins. The button must follow that rather than
        assert its own idea of the state.
        """
        if self._live_button.isChecked() == active:
            self._live_button.setText("Stop live view" if active else "Start live view")
            return
        blocked = self._live_button.blockSignals(True)
        try:
            self._live_button.setChecked(active)
        finally:
            self._live_button.blockSignals(blocked)
        self._live_button.setText("Stop live view" if active else "Start live view")

    def _refresh_and_read(self) -> None:
        refresh = getattr(self._mic, "refresh_state", None)
        if callable(refresh):
            refresh()
        self._resync_values()

    def _safe_resync(self) -> None:
        try:
            self._refresh_and_read()
        except AutoAcemError:
            self._lock_stale_controls()

    def _lock_stale_controls(self) -> None:
        self._set_controls_enabled(False)
        self._sync_button.setEnabled(not self._running)

    def _resync_values(self) -> None:
        self._updating = True
        self._out_of_range = {}
        try:
            mode = self._mic.get_optical_mode()
            self._mode_label.setText(mode.value.upper())
            stem = mode is OpticalMode.STEM
            self._fov.setEnabled(stem and not self._running)
            self._fov.setToolTip("" if stem else "Field of view is STEM-only")
            if stem:
                self._apply_fov_display(self._mic.get_field_of_view())
            self._set_spin(self._defocus, self._mic.get_defocus(), "nm")
            stage = self._mic.get_stage()
            for axis, (spin, unit) in self._stage_spins.items():
                value = getattr(stage, axis)
                if value is None:  # e.g. beta on a single-tilt holder
                    spin.setEnabled(False)
                    spin.setToolTip("Axis not available on this holder")
                else:
                    spin.setEnabled(not self._running)
                    self._set_spin(spin, value, unit)
            self._blank_check.setChecked(self._mic.is_beam_blanked())
            for name in self._detector_rows:
                self._show_detector(name, self._mic.get_detector_insertion(name))
            for name, (spin, unit) in self._controls.items():
                self._set_spin(spin, self._mic.get_control_value(name), unit)
            if not self._running:
                # Every read landed: the display is live, so unlock. (FOV and
                # stage set their conditional enablement above; a failure
                # anywhere lands in the caller's except, which locks all.)
                self._defocus.setEnabled(self._defocus not in self._out_of_range)
                self._blank_check.setEnabled(True)
                for spin, _unit in self._controls.values():
                    spin.setEnabled(spin not in self._out_of_range)
                self._sync_button.setEnabled(True)
                self._live_button.setEnabled(True)
        finally:
            self._updating = False

    def _set_spin(self, spin: QDoubleSpinBox, value_si: float, unit: str) -> None:
        """Display one live value, and refuse to show a clamped one as real.

        The travel limits added for the column make Qt's silent clamp
        dangerous for the first time. A stage standing outside a control's
        range used to be impossible (the ranges were ±100 mm); now, if the
        limits here are set tighter than the real stage, ``setValue`` clamps,
        the operator sees a plausible wrong number — and their next 0.1 µm
        nudge commits *that* number, moving the axis by the whole difference.
        Measured on the twin: a stage at 1500 µm displayed as 1000 µm turned
        one down-step into a 500 µm move.

        So a value the control cannot hold disables the control instead. The
        row stays visible and honest, and the axis is not commitable until
        the range is corrected or the axis is driven back inside it by other
        means.
        """
        display = value_si / UNIT_FACTOR[unit]
        if display < spin.minimum() or display > spin.maximum():
            self._out_of_range[spin] = self._spin_labels.get(spin, "a control")
            spin.setEnabled(False)
            spin.setToolTip(
                f"The column reads {display:.4g} {unit}, outside this "
                f"control's range ({spin.minimum():g} to {spin.maximum():g} "
                f"{unit}). The number shown is clamped, so this control is "
                "disabled — nudging it would command a move of the whole "
                "difference. Widen the limit in instrument_panel.py if the "
                "instrument really travels this far."
            )
        spin.setValue(display)

    # -- run lifecycle -------------------------------------------------------

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in self._lockable:
            widget.setEnabled(enabled)

    def set_running(self, running: bool) -> None:
        """Lock every control while a recipe run owns the instrument.

        The flag is raised BEFORE widgets are disabled: disabling steals
        focus, which flushes pending typed edits through valueChanged, and
        the commit handlers drop them on the raised flag. Unlocking does NOT
        re-enable anything — values may be stale (keep_on_success) — widgets
        come back only through the successful sync() the console issues next.
        """
        self._running = running
        if running:
            self._set_controls_enabled(False)
            self._show_status(_LOCKED_MESSAGE, role="locked")
        else:
            self._show_status("", role="idle")

    # -- status / theme ------------------------------------------------------

    def show_error(self, text: str) -> None:
        """Surface a failure the console hit on this dock's behalf."""
        self._show_status(text, role="error")

    def _show_status(self, text: str, *, role: str) -> None:
        self._status_role = role
        self._status.setText(text)
        self._apply_status_style()

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self._apply_status_style()
        for spin in self._pending:
            self._apply_pending_style(spin)

    def _apply_status_style(self) -> None:
        p = palette(self._dark)
        color = {"locked": p.busy, "error": p.bad, "pending": p.busy}.get(self._status_role, p.dim)
        self._status.setStyleSheet(f"color: {color};")


__all__ = ["InstrumentPanel"]
