"""The ptychography lookup dialog: the table recomputes on every edit, and the console offers it."""

from __future__ import annotations

from pathlib import Path

import pytest

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.ptycho_lookup_dialog import PtychoLookupDialog


def _header(dialog: PtychoLookupDialog) -> list[str]:
    return [dialog.table.horizontalHeaderItem(i).text() for i in range(dialog.table.columnCount())]


def _cell(dialog: PtychoLookupDialog, row: int, name: str) -> str:
    return dialog.table.item(row, _header(dialog).index(name)).text()


def test_defaults_build_the_300kv_table(qtbot) -> None:
    dialog = PtychoLookupDialog()
    qtbot.addWidget(dialog)
    assert "300 kV, alpha 30 mrad, EMPAD at 270 mm" in dialog.summary.text()
    assert dialog.table.rowCount() == 10  # five default steps at each of two currents
    assert _cell(dialog, 0, "step A") == "0.3"
    assert _cell(dialog, 0, "defocus nm") == "focused"
    assert "drift A" in _header(dialog)
    assert dialog.status.text() == ""
    dialog.drift_pm_s.setValue(0.0)
    assert "drift A" not in _header(dialog)


def test_a_target_dose_fills_the_step_and_flags_the_window(qtbot) -> None:
    dialog = PtychoLookupDialog(currents_pa=(5.0,), doses=(1e3,), material="mapbi3")
    qtbot.addWidget(dialog)
    assert dialog.mode.currentText().startswith("Target doses")
    assert dialog.table.rowCount() == 1
    assert _cell(dialog, 0, "step A") == "5.33"
    assert _cell(dialog, 0, "window").endswith("NO")
    assert "SSB passes" in _header(dialog) and "cells" in _header(dialog)
    dialog.camera_length_mm.setCurrentText("430")
    assert not _cell(dialog, 0, "window").endswith("NO")
    assert "| pA |" in dialog.markdown()
    assert "EMPAD at 430 mm" in dialog.text()


def test_200kv_names_the_blank_until_an_aperture_is_typed(qtbot) -> None:
    dialog = PtychoLookupDialog()
    qtbot.addWidget(dialog)
    assert not dialog.aperture_mrad.isEnabled()
    dialog.ht_kv.setValue(200)
    assert "200 kV" in dialog.status.text()
    assert dialog.table.rowCount() == 0
    with pytest.raises(ValueError, match="200 kV"):
        dialog.markdown()
    dialog.aperture_auto.setChecked(False)
    dialog.aperture_mrad.setValue(13.0)
    assert dialog.status.text() == ""
    assert dialog.table.rowCount() == 10
    assert "alpha 13 mrad" in dialog.summary.text()


def test_bad_text_is_a_status_line_not_a_crash(qtbot) -> None:
    dialog = PtychoLookupDialog()
    qtbot.addWidget(dialog)
    dialog.currents_pa.setText("five")
    assert "probe current" in dialog.status.text()
    assert dialog.table.rowCount() == 0
    dialog.currents_pa.setText("5")
    assert dialog.table.rowCount() == 5
    dialog.camera_length_mm.setCurrentText("far")
    assert "camera length" in dialog.status.text()
    dialog.camera_length_mm.setCurrentText("270")
    assert dialog.status.text() == ""


def test_switching_the_mode_swaps_only_the_default_list(qtbot) -> None:
    dialog = PtychoLookupDialog()
    qtbot.addWidget(dialog)
    dialog.mode.setCurrentIndex(1)
    assert dialog.values.text().startswith("1e5")
    dialog.values.setText("2e4")
    dialog.mode.setCurrentIndex(0)
    assert dialog.values.text() == "2e4"  # a typed list survives the switch


def test_console_twin_menu_opens_the_dialog_once(qtbot, tmp_path: Path) -> None:
    config = SiteConfig(
        name="qtui-twin",
        backend=TwinBackendConfig(seed=3, particle_count=60),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        twin_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Twin")
        action = next(a for a in twin_menu.actions() if a.text() == "Ptychography lookup…")
        assert action.isEnabled()
        action.trigger()
        dialog = window._ptycho_lookup
        assert isinstance(dialog, PtychoLookupDialog) and dialog.isVisible()
        action.trigger()
        assert window._ptycho_lookup is dialog
        dialog.close()
    finally:
        window.close()
