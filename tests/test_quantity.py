"""UnitSpinBox: explicit typed units, converted into the field's display unit."""

from __future__ import annotations

import pytest
from PySide6.QtGui import QValidator

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.qtui.forms import ParamsForm
from autoacem.qtui.panels import InstrumentPanel
from autoacem.qtui.quantity import UnitSpinBox
from autoacem.recipes.autofocus import AutofocusHillClimb


@pytest.fixture()
def um_spin(qtbot) -> UnitSpinBox:
    spin = UnitSpinBox("um")
    spin.setDecimals(3)
    spin.setRange(1e-3, 1000.0)
    qtbot.addWidget(spin)
    return spin


def test_explicit_unit_is_converted_into_the_display_unit(um_spin) -> None:
    assert um_spin.valueFromText("150 nm") == pytest.approx(0.15)
    assert um_spin.valueFromText("0.04um") == pytest.approx(0.04)
    assert um_spin.valueFromText("2e-3 mm") == pytest.approx(2.0)
    state, _text, _pos = um_spin.validate("150 nm", 0)
    assert state == QValidator.State.Acceptable


def test_bare_number_means_the_shown_unit(um_spin) -> None:
    assert um_spin.valueFromText("2.5") == pytest.approx(2.5)  # µm, as displayed
    assert um_spin.valueFromText(" 2.5 µm ") == pytest.approx(2.5)


def test_micro_sign_variants_and_degree_symbol(qtbot, um_spin) -> None:
    assert um_spin.valueFromText("3 µm") == pytest.approx(3.0)
    assert um_spin.valueFromText("3 μm") == pytest.approx(3.0)  # Greek mu
    deg_spin = UnitSpinBox("deg")
    qtbot.addWidget(deg_spin)
    deg_spin.setDecimals(3)
    assert deg_spin.valueFromText("2°") == pytest.approx(2.0)
    assert deg_spin.valueFromText("50 mrad") == pytest.approx(2.8648, abs=1e-3)


def test_wrong_family_stays_intermediate_and_uncommitted(um_spin) -> None:
    um_spin.setValue(2.0)
    state, _text, _pos = um_spin.validate("5 s", 0)
    assert state == QValidator.State.Intermediate  # time into a length field
    assert um_spin.valueFromText("5 s") == pytest.approx(2.0)  # keeps the value
    state, _text, _pos = um_spin.validate("5 parsec", 0)
    assert state == QValidator.State.Intermediate


def test_display_unit_reskin_rejects_cross_family(um_spin) -> None:
    with pytest.raises(ValueError):
        um_spin.set_display_unit("deg", decimals=2, step=0.5, low=-80.0, high=80.0)
    with pytest.raises(ValueError):
        UnitSpinBox("px")


def test_fov_field_accepts_nm_while_showing_um(qtbot) -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10))
    panel = InstrumentPanel(twin)
    qtbot.addWidget(panel)
    try:
        assert panel._fov.text() == "2.000 µm"  # twin starts at 2 µm
        # The exact complaint: type a value in nm while the field shows µm.
        panel._fov.lineEdit().setText("150 nm")
        panel._fov.interpretText()
        assert twin.get_field_of_view() == pytest.approx(1.5e-7)
        # ... and the display followed the value across the unit boundary.
        assert panel._fov.text() == "150.0 nm"
        assert panel._fov.value() == pytest.approx(150.0)
    finally:
        twin.close()


def test_recipe_form_dwell_accepts_ms_while_showing_us(qtbot) -> None:
    form = ParamsForm(AutofocusHillClimb.Params.model_json_schema())
    qtbot.addWidget(form)
    widget, _kind, _unit = form._widgets["dwell_time_s"]
    assert isinstance(widget, UnitSpinBox)
    widget.lineEdit().setText("0.5 ms")
    widget.interpretText()
    assert widget.value() == pytest.approx(500.0)  # µs display
    assert form.values()["dwell_time_s"] == pytest.approx(5e-4)


def test_no_qt_suffix_so_the_unit_is_deletable(um_spin) -> None:
    """Regression: Qt's suffix validator force-re-appends a missing suffix,
    which made the unit impossible to delete and let half-edited text commit
    under the wrong unit. The unit now lives in the text body instead."""
    assert um_spin.suffix() == ""
    um_spin.setValue(2.0)
    assert um_spin.text() == "2.000 µm"
    # Select-all-and-retype with no unit at all: bare number = shown unit.
    um_spin.lineEdit().setText("5")
    um_spin.interpretText()
    assert um_spin.value() == pytest.approx(5.0)


def test_fov_going_back_to_um_from_nm(qtbot) -> None:
    """From the nm display, typing a µm value must land in µm — and a
    backend-refused value must revert, never stick."""
    twin = TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10))
    panel = InstrumentPanel(twin)
    qtbot.addWidget(panel)
    try:
        panel._fov.lineEdit().setText("150 nm")
        panel._fov.interpretText()
        assert panel._fov.text() == "150.0 nm"
        # Back up with an explicit unit while the field shows nm.
        panel._fov.lineEdit().setText("2 um")
        panel._fov.interpretText()
        assert twin.get_field_of_view() == pytest.approx(2e-6)
        assert panel._fov.text() == "2.000 µm"
        # The widget's range is wider than the twin's, so a value the backend
        # refuses is still typable: the error shows and the display reverts to
        # the live value. (Above the twin's 100 µm ceiling — its floor is now
        # one ångström, below the widget's own 1 nm minimum.)
        panel._fov.lineEdit().setText("500 um")
        panel._fov.interpretText()
        assert panel._status_role == "error"
        assert twin.get_field_of_view() == pytest.approx(2e-6)
        assert panel._fov.text() == "2.000 µm"
    finally:
        twin.close()


def test_a_speed_field_takes_any_speed_unit_and_no_length(qtbot) -> None:
    # The drift tracker's speed bound (DESIGN §3.25): nm/s shown, pm/s typed.
    from autoacem.tools import DriftTrackerParams

    spin = UnitSpinBox("nm/s")
    qtbot.addWidget(spin)
    spin.setDecimals(3)
    spin.setRange(0.0, 1e6)
    assert spin.valueFromText("500 pm/s") == pytest.approx(0.5)
    assert spin.valueFromText("2 µm/s") == pytest.approx(2000.0)
    state, _text, _pos = spin.validate("4 nm", 0)
    assert state == QValidator.State.Intermediate  # a length is not a speed
    form = ParamsForm(DriftTrackerParams.model_json_schema())
    qtbot.addWidget(form)
    assert form.values()["max_speed_m_per_s"] == pytest.approx(5e-9)
