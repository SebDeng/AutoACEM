"""Offscreen tests for the manual instrument-control dock.

The panel runs against the real digital twin (instant, no hardware); a
minimal no-controls fake proves the corrector group is capability-gated.
"""

from __future__ import annotations

import math

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.qtui.panels import InstrumentPanel


def _twin(**kwargs) -> TwinMicroscope:
    return TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10, **kwargs))


@pytest.fixture()
def twin():
    mic = _twin()
    yield mic
    mic.close()


@pytest.fixture()
def panel(qtbot, twin):
    widget = InstrumentPanel(twin)
    qtbot.addWidget(widget)
    return widget


# -- display -----------------------------------------------------------------


def test_panel_shows_state_in_human_units(panel) -> None:
    assert panel._mode_label.text() == "STEM"
    assert panel._fov.value() == pytest.approx(2.0)  # 2e-6 m in µm
    assert panel._fov.text().endswith(" µm")
    assert panel._defocus.value() == pytest.approx(1000.0)  # 1e-6 m in nm
    assert panel._defocus.text().endswith(" nm")
    alpha_spin, _unit = panel._stage_spins["alpha"]
    assert alpha_spin.text().endswith(" °")


def test_corrector_group_present_on_the_twin(panel) -> None:
    assert set(panel._controls) == {
        "A1.x", "A1.y", "B2.x", "B2.y", "A2.x", "A2.y",
        "beam_tilt.x", "beam_tilt.y", "beam_shift.x", "beam_shift.y",
    }
    spin, unit = panel._controls["beam_tilt.x"]
    assert unit == "mrad"
    assert spin.value() == pytest.approx(0.0)
    _shift_spin, shift_unit = panel._controls["beam_shift.x"]
    assert shift_unit == "um"


def test_corrector_group_absent_without_the_control_seam(qtbot, twin) -> None:
    class NoControls:
        """Duck-typed stand-in: full read surface, no string-control seam."""

        def __getattr__(self, name):  # delegate everything else to the twin
            return getattr(twin, name)

        def get_control_value(self, name: str) -> float:
            from autoacem.errors import NotSupportedError

            raise NotSupportedError(f"no control named {name!r}")

    widget = InstrumentPanel(NoControls())
    qtbot.addWidget(widget)
    assert widget._controls == {}


# -- writes ------------------------------------------------------------------


def test_defocus_write_routes_si(panel, twin) -> None:
    panel._defocus.setValue(500.0)  # nm
    assert twin.get_defocus() == pytest.approx(5e-7)


def test_fov_write_routes_si_and_flips_to_nm(panel, twin) -> None:
    panel._fov.setValue(0.04)  # µm = 40 nm
    assert twin.get_field_of_view() == pytest.approx(4e-8)
    # Below 1 µm the display flips to nm — "40.0 nm", never "0.0400 µm".
    assert panel._fov.text().endswith(" nm")
    assert panel._fov.value() == pytest.approx(40.0)
    panel._fov.setValue(2000.0)  # nm = 2 µm: flips back
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    assert panel._fov.text().endswith(" µm")
    assert panel._fov.value() == pytest.approx(2.0)


def test_corrector_write_routes_si(panel, twin) -> None:
    spin, _unit = panel._controls["A1.x"]
    spin.setValue(4.0)  # nm
    assert twin.get_control_value("A1.x") == pytest.approx(4e-9)
    tilt_spin, _unit = panel._controls["beam_tilt.y"]
    tilt_spin.setValue(1.5)  # mrad
    assert twin.get_control_value("beam_tilt.y") == pytest.approx(1.5e-3)
    shift_spin, _unit = panel._controls["beam_shift.x"]
    shift_spin.setValue(2.5)  # µm — the manual beam park
    assert twin.get_control_value("beam_shift.x") == pytest.approx(2.5e-6)


def test_stage_write_routes_si_and_degrees(panel, twin) -> None:
    x_spin, _unit = panel._stage_spins["x"]
    x_spin.setValue(5.0)  # µm
    assert twin.get_stage().x == pytest.approx(5e-6)
    alpha_spin, _unit = panel._stage_spins["alpha"]
    alpha_spin.setValue(10.0)  # degrees
    assert twin.get_stage().alpha == pytest.approx(math.radians(10.0))
    # A single-axis write leaves every other axis untouched.
    assert twin.get_stage().y == pytest.approx(0.0)


def test_blanker_checkbox_routes(panel, twin) -> None:
    panel._blank_check.setChecked(True)
    assert twin.is_beam_blanked() is True
    panel._blank_check.setChecked(False)
    assert twin.is_beam_blanked() is False


def test_refused_write_shows_the_error_and_reverts(panel, twin) -> None:
    panel._fov.setValue(200.0)  # µm = 2e-4 m, beyond the twin's 1e-4 max
    assert panel._status_role == "error"
    assert "field of view" in panel._status.text()
    # The refused value was rolled back to the live one.
    assert panel._fov.value() == pytest.approx(2.0)
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    # The next good write clears the error.
    panel._fov.setValue(1.0)
    assert panel._status_role == "idle"
    assert twin.get_field_of_view() == pytest.approx(1e-6)


# -- sync and the run lock ---------------------------------------------------


def test_sync_picks_up_external_changes(panel, twin) -> None:
    twin.set_defocus(2.5e-7)  # e.g. another client, or a recipe's keep
    twin.set_control_value("A1.y", -3e-9)
    panel.sync()
    assert panel._defocus.value() == pytest.approx(250.0)
    spin, _unit = panel._controls["A1.y"]
    assert spin.value() == pytest.approx(-3.0)


def test_sync_does_not_echo_values_back_as_writes(qtbot) -> None:
    from autoacem.events import EventBus

    events = EventBus()
    seen = []
    events.subscribe(seen.append)
    mic = TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10), events)
    try:
        mic.set_defocus(2.5e-7)
        widget = InstrumentPanel(mic)
        qtbot.addWidget(widget)
        commands_before = len([e for e in seen if e.kind == "command"])
        widget.sync()
        commands_after = len([e for e in seen if e.kind == "command"])
        # A sync is a pure re-read: zero command events, state untouched.
        assert commands_after == commands_before
        assert mic.get_defocus() == pytest.approx(2.5e-7)
    finally:
        mic.close()


def test_locked_while_a_run_owns_the_instrument(panel) -> None:
    panel.set_running(True)
    assert not panel._defocus.isEnabled()
    assert not panel._blank_check.isEnabled()
    assert not panel._sync_button.isEnabled()
    spin, _unit = panel._controls["A1.x"]
    assert not spin.isEnabled()
    assert panel._status.text() == "Run in progress — controls locked"
    panel.set_running(False)
    # Unlock is earned by a successful sync, never granted by the flag alone:
    # the display may be stale (keep_on_success) until the re-read lands.
    assert not panel._defocus.isEnabled()
    panel.sync()
    assert panel._defocus.isEnabled()
    assert panel._sync_button.isEnabled()
    assert panel._status.text() == ""


def test_commit_dropped_while_a_run_owns_the_instrument(panel, twin) -> None:
    panel.set_running(True)
    # A programmatic value change (e.g. the focus-out flush of a pending
    # typed edit when locking disables the widget) must never hit the
    # adapter while the run's worker thread owns it.
    panel._defocus.setValue(123.0)
    assert twin.get_defocus() == pytest.approx(1e-6)  # untouched
    panel.set_running(False)
    panel.sync()
    assert panel._defocus.value() == pytest.approx(1000.0)  # display healed


def test_commit_reads_back_silently_clamped_values(panel, twin) -> None:
    tilt_spin, _unit = panel._controls["beam_tilt.x"]
    tilt_spin.setValue(100.0)  # mrad — the twin silently clamps at ±50
    assert twin.get_control_value("beam_tilt.x") == pytest.approx(50e-3)
    # The dock shows what the column holds, never the refused request.
    assert tilt_spin.value() == pytest.approx(50.0)
    assert panel._status_role == "idle"


def test_sync_failure_keeps_controls_locked(qtbot, twin) -> None:
    from autoacem.errors import AdapterError

    class Flaky:
        """Delegates to the twin until ``failing`` is set."""

        failing = False

        def __getattr__(self, name):
            if self.failing and name == "get_optical_mode":
                def boom():
                    raise AdapterError("wire down")

                return boom
            return getattr(twin, name)

    mic = Flaky()
    panel = InstrumentPanel(mic)
    qtbot.addWidget(panel)
    assert panel._defocus.isEnabled()

    mic.failing = True
    panel.set_running(True)
    panel.set_running(False)
    panel.sync()  # the post-run resync hits the dead wire
    assert not panel._defocus.isEnabled()
    assert not panel._blank_check.isEnabled()
    assert panel._sync_button.isEnabled()  # the retry handle stays live
    assert panel._status_role == "error"
    assert "controls locked" in panel._status.text()

    mic.failing = False
    panel.sync()  # the wire is back: a successful sync is the unlock path
    assert panel._defocus.isEnabled()
    assert panel._status.text() == ""


# -- a typed value is not in the column until it is committed ---------------


def test_a_typed_value_is_marked_pending_until_enter_writes_it(panel, twin, qtbot) -> None:
    """Typing commits nothing (keyboard tracking is off) — the dock now says so.

    Without the mark, values typed during a live view look written while the
    frames stay unchanged: the write would happen only on the focus-out that
    Stop live view causes.
    """
    from PySide6.QtCore import Qt

    spin, _unit = panel._controls["A1.x"]
    spin.setFocus()
    spin.selectAll()
    qtbot.keyClicks(spin, "5")
    assert twin.get_control_value("A1.x") == pytest.approx(0.0)  # not written
    assert spin in panel._pending
    assert panel._status_role == "pending"
    assert panel._status.text().startswith("A1 x: typed, not written yet")
    assert "border" in spin.styleSheet()
    qtbot.keyClick(spin, Qt.Key.Key_Return)
    assert twin.get_control_value("A1.x") == pytest.approx(5e-9)
    assert spin not in panel._pending
    assert panel._status_role == "idle" and panel._status.text() == ""
    assert spin.styleSheet() == ""


def test_leaving_a_typed_field_writes_it_and_clears_the_mark(panel, twin, qtbot) -> None:
    """The focus-out is what Stop live view caused; it is the same event here."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtWidgets import QApplication

    spin, _unit = panel._controls["B2.x"]
    spin.selectAll()
    qtbot.keyClicks(spin, "10")
    assert spin in panel._pending
    assert twin.get_control_value("B2.x") == pytest.approx(0.0)
    # Offscreen, focus is not reliably delivered by setFocus on a hidden
    # window, so the field gets the event a click elsewhere would send it:
    # QAbstractSpinBox interprets the text and commits on it.
    QApplication.sendEvent(spin, QFocusEvent(QEvent.Type.FocusOut))
    assert twin.get_control_value("B2.x") == pytest.approx(1e-8)
    assert spin not in panel._pending
    assert panel._status_role == "idle"


def test_a_programmatic_or_synced_value_is_never_pending(panel, twin) -> None:
    spin, _unit = panel._controls["A1.y"]
    spin.setValue(3.0)  # arrows and setValue commit at once
    assert twin.get_control_value("A1.y") == pytest.approx(3e-9)
    assert not panel._pending and panel._status_role == "idle"
    twin.set_control_value("A1.y", 7e-9)
    panel.sync()
    assert spin.value() == pytest.approx(7.0)
    assert not panel._pending and panel._status_role == "idle"


def test_the_pending_mark_survives_an_error_shown_meanwhile(panel, twin) -> None:
    """An error from another field does not un-mark a field still being typed into."""
    spin, _unit = panel._controls["A2.x"]
    spin.lineEdit().textEdited.emit("12")
    assert spin in panel._pending
    panel._fov.setValue(200.0)  # refused by the twin: error status
    assert panel._status_role == "error"
    assert spin in panel._pending and "border" in spin.styleSheet()
    spin.editingFinished.emit()
    assert spin not in panel._pending and spin.styleSheet() == ""
    # The error line is not the pending line's to clear.
    assert panel._status_role == "error"
