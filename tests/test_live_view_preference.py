"""The live view's frame size and dwell are an operator preference, editable while it runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QSettings

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.qtui import preferences as preferences_module
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.live_view_dialog import LiveViewDialog, frame_time_text
from autoacem.qtui.preferences import (
    DEFAULT_LIVE_VIEW_DWELL_US,
    DEFAULT_LIVE_VIEW_SIZE_PX,
    MAX_LIVE_VIEW_SIZE_PX,
    MIN_LIVE_VIEW_DWELL_US,
    LiveViewPreference,
    clamp_live_view,
    load_live_view,
    save_live_view,
)


@pytest.fixture()
def ini_settings(tmp_path: Path, monkeypatch) -> Path:
    """Point the preference store at a throwaway INI, never the operator's own."""
    path = tmp_path / "prefs.ini"
    monkeypatch.setattr(
        preferences_module,
        "console_settings",
        lambda: QSettings(str(path), QSettings.Format.IniFormat),
    )
    return path


def test_unset_is_the_shipped_default(ini_settings: Path) -> None:
    assert load_live_view() == LiveViewPreference(
        size_px=DEFAULT_LIVE_VIEW_SIZE_PX, dwell_us=DEFAULT_LIVE_VIEW_DWELL_US
    )


def test_saved_values_come_back_and_are_clamped(ini_settings: Path) -> None:
    save_live_view(LiveViewPreference(size_px=1024, dwell_us=2.5))
    assert load_live_view() == LiveViewPreference(size_px=1024, dwell_us=2.5)
    save_live_view(LiveViewPreference(size_px=100_000, dwell_us=0.0))
    assert load_live_view() == LiveViewPreference(
        size_px=MAX_LIVE_VIEW_SIZE_PX, dwell_us=MIN_LIVE_VIEW_DWELL_US
    )


def test_a_hand_edited_value_falls_back_rather_than_bricking(ini_settings: Path) -> None:
    store = QSettings(str(ini_settings), QSettings.Format.IniFormat)
    store.setValue("live_view/size_px", "lots")
    store.sync()
    assert load_live_view() == LiveViewPreference()


def test_frame_time_is_the_scan_alone() -> None:
    assert LiveViewPreference(512, 1.0).frame_time_s == pytest.approx(0.262144)
    assert frame_time_text(LiveViewPreference(512, 1.0)) == "≈ 262 ms per frame"
    assert frame_time_text(LiveViewPreference(1024, 20.0)) == "≈ 21.0 s per frame"
    assert clamp_live_view(LiveViewPreference(16, 5000.0)).size_px == 64


def test_dialog_round_trips_and_recomputes_the_frame_time(qtbot) -> None:
    dialog = LiveViewDialog(current=LiveViewPreference(size_px=512, dwell_us=1.0))
    qtbot.addWidget(dialog)
    assert dialog.values() == LiveViewPreference(size_px=512, dwell_us=1.0)
    assert dialog.frame_time.text() == "≈ 262 ms per frame"
    dialog.size_spin.setValue(1024)
    dialog.dwell_spin.setValue(4.0)
    assert dialog.values() == LiveViewPreference(size_px=1024, dwell_us=4.0)
    assert dialog.frame_time.text() == "≈ 4.2 s per frame"


def test_console_offers_the_entry_and_restarts_a_running_view_in_place(
    qtbot, tmp_path: Path, ini_settings: Path
) -> None:
    config = SiteConfig(
        name="qtui-live-view-pref",
        backend=TwinBackendConfig(seed=5, particle_count=20),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        settings_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Settings")
        assert "Live view…" in [a.text() for a in settings_menu.actions()]
        assert window._live_view_settings().size_px == DEFAULT_LIVE_VIEW_SIZE_PX

        shapes: list[tuple[int, ...]] = []
        window._live_bridge.partial_received.connect(
            lambda data, info: (
                shapes.append(np.asarray(data).shape) if info.get("live_view") else None
            )
        )
        window._on_live_view_requested(True)
        qtbot.waitUntil(lambda: window._microscope.is_live_view_running(), timeout=5000)
        target = window._live_view_target
        assert target is not None
        qtbot.waitUntil(lambda: (DEFAULT_LIVE_VIEW_SIZE_PX,) * 2 in shapes, timeout=5000)

        window.set_live_view_preference(LiveViewPreference(size_px=128, dwell_us=0.5))
        # Saved for the next console, applied to this one, and the view did
        # not move to another panel.
        assert load_live_view() == LiveViewPreference(size_px=128, dwell_us=0.5)
        assert window._live_view_settings().dwell_time_s == pytest.approx(5e-7)
        assert window._microscope.is_live_view_running()
        assert window._live_view_target is target
        qtbot.waitUntil(lambda: (128, 128) in shapes, timeout=5000)

        window._on_live_view_requested(False)
        qtbot.waitUntil(lambda: not window._microscope.is_live_view_running(), timeout=5000)
        # With no view running, the preference is just stored.
        window.set_live_view_preference(LiveViewPreference(size_px=256, dwell_us=1.0))
        assert not window._microscope.is_live_view_running()
        assert window._live_view_settings().size_px == 256
    finally:
        window.close()
