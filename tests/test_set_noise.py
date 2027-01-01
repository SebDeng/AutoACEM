"""What the sample does under the probe can be changed at runtime — on the twin, the hybrid,
and from the console's Twin menu."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog

from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    DataConfig,
    HybridBackendConfig,
    SiteConfig,
    TwinBackendConfig,
    TwinNoiseConfig,
)
from autoacem.errors import AdapterError
from autoacem.events import EventBus
from autoacem.instrument.types import ScanSettings, StagePosition
from autoacem.qtui import drift_dialog as dialog_module
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.drift_dialog import DriftDialog

_DRIFT = TwinNoiseConfig(drift_velocity_m_per_s=(2e-9, 0.0))  # 2 nm/s: a quiet room's worth
#: A drift the frame cannot miss: 64 px at 50 us is 0.2 s of twin time, and
#: 100 nm/s over that at 3 nm/px shears the frame six pixels top to bottom.
#: The dwell stays short because the analytic path's counts scale with it
#: and a millisecond dwell saturates every pixel to the same 65535.
_SHEAR = TwinNoiseConfig(drift_velocity_m_per_s=(1e-7, 0.0))
_FRAME = ScanSettings(size_px=64, dwell_time_s=5e-5)


def test_set_noise_moves_the_next_frame_and_leaves_the_rest_of_the_config_alone() -> None:
    bus = EventBus()
    seen: list[dict] = []
    bus.subscribe(lambda event: seen.append(event.payload) if event.kind == "command" else None)
    twin = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey"), bus)
    still = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey"))
    try:
        for scope in (twin, still):
            scope.set_field_of_view(2e-7)
        assert twin.current_noise() == TwinNoiseConfig()
        before = twin._config
        twin.set_noise(_SHEAR)
        assert twin.current_noise() == _SHEAR
        # The very next frame is taken under the drift: it is not the frame
        # the same seed gives with the sample standing still.
        (drifted,) = twin.acquire_stem_frames(_FRAME, ["HAADF"])
        (unmoved,) = still.acquire_stem_frames(_FRAME, ["HAADF"])
        assert not np.array_equal(drifted.data, unmoved.data)
        assert drifted.data.max() < 65535  # a difference, not two saturated frames
        # Everything but the noise block is what it was.
        assert twin._config.model_copy(update={"noise": before.noise}) == before
        assert any(
            p.get("name") == "set_noise" and p.get("drift_velocity_m_per_s") == [1e-7, 0.0]
            for p in seen
        )
        # Off again is off again: the predicate the render stage skips on.
        twin.set_noise(TwinNoiseConfig())
        assert twin.current_noise().is_off
    finally:
        twin.close()
        still.close()


def test_a_drift_set_at_runtime_shears_the_frame_as_a_configured_one_does() -> None:
    """The runtime door and the site file are the same drift, to the pixel."""
    configured = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey", noise=_SHEAR))
    switched = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey"))
    try:
        for twin in (configured, switched):
            twin.set_field_of_view(2e-7)
        switched.set_noise(_SHEAR)
        (a,) = configured.acquire_stem_frames(_FRAME, ["HAADF"])
        (b,) = switched.acquire_stem_frames(_FRAME, ["HAADF"])
        assert np.array_equal(a.data, b.data)
    finally:
        configured.close()
        switched.close()


def test_set_noise_is_refused_by_the_config_s_own_rules_and_changes_nothing() -> None:
    """Two different nonzero source sizes for one source: refused at load, refused here."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            supercell=(2, 2),
            smatrix_interpolation=2,
            illumination={"source_fwhm_m": 5e-11, "points": 9},
            noise=TwinNoiseConfig(source_fwhm_m=5e-11),
        )
    )
    try:
        with pytest.raises(AdapterError, match="source_fwhm_m"):
            twin.set_noise(TwinNoiseConfig(source_fwhm_m=1e-10))
        assert twin.current_noise().source_fwhm_m == 5e-11
    finally:
        twin.close()


def test_the_settle_rings_along_the_next_stage_move() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey"))
    try:
        twin.set_noise(TwinNoiseConfig(drift_settle_amplitude_m=1e-8, drift_settle_time_s=5.0))
        twin.move_stage(StagePosition(x=1e-6))
        assert twin._last_stage_move is not None
        assert twin.current_noise().drifts_the_sample
    finally:
        twin.close()


def test_hybrid_forwards_set_noise_to_its_twin_and_records_it() -> None:
    bus = EventBus()
    seen: list[dict] = []
    bus.subscribe(lambda event: seen.append(event.payload) if event.kind == "command" else None)
    hybrid = HybridTwinMicroscope(
        HybridBackendConfig(host="fakes", sample="au_holey"),
        bus,
        inner=TwinMicroscope(TwinBackendConfig(seed=1)),
    )
    try:
        assert hybrid.current_noise() == TwinNoiseConfig()
        hybrid.set_noise(_DRIFT)
        assert hybrid.current_noise() == _DRIFT
        assert hybrid._twin.current_noise() == _DRIFT
        assert any(p.get("name") == "set_noise" for p in seen)
    finally:
        hybrid.close()


# -- the console ---------------------------------------------------------------


def _config(root: Path, name: str = "qtui-drift") -> SiteConfig:
    return SiteConfig(
        name=name,
        backend=TwinBackendConfig(seed=3, particle_count=60),
        data=DataConfig(root=root / "outputs"),
    )


def _drift_action(window: ConsoleWindow) -> QAction:
    return next(a for a in window._twin_menu.actions() if a.text() == "Drift…")


def test_dialog_shows_human_units_and_hands_back_si(qtbot) -> None:
    current = TwinNoiseConfig(
        drift_velocity_m_per_s=(2e-11, -1e-11),
        drift_settle_amplitude_m=5e-10,
        drift_settle_time_s=2.0,
        scan_noise_rms_m=2e-11,
        source_fwhm_m=5e-11,  # not the dialog's: carried across untouched
        flyback_s=1e-4,
    )
    dialog = DriftDialog(current=current)
    qtbot.addWidget(dialog)
    assert dialog.velocity_x.value() == pytest.approx(0.02)
    assert dialog.velocity_y.value() == pytest.approx(-0.01)
    assert dialog.settle_amplitude.value() == pytest.approx(0.5)
    assert dialog.settle_time.value() == pytest.approx(2.0)
    assert dialog.scan_noise.value() == pytest.approx(0.02)
    assert dialog.values() == current  # untouched: the block's own numbers, to the bit
    dialog.velocity_x.setValue(1.5)
    dialog.settle_amplitude.setValue(0.0)
    dialog.scan_noise.setValue(0.05)
    got = dialog.values()
    assert got.drift_velocity_m_per_s == (pytest.approx(1.5e-9), -1e-11)
    assert got.drift_settle_amplitude_m == 0.0
    assert got.scan_noise_rms_m == pytest.approx(5e-11)
    assert got.source_fwhm_m == 5e-11 and got.flyback_s == 1e-4


def test_an_untouched_field_is_not_requantised(qtbot) -> None:
    current = TwinNoiseConfig(drift_velocity_m_per_s=(1.2345e-11, 0.0))
    dialog = DriftDialog(current=current)
    qtbot.addWidget(dialog)
    assert dialog.values().drift_velocity_m_per_s == (1.2345e-11, 0.0)


def test_console_twin_menu_sets_the_drift_and_a_refusal_is_a_dialog(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    window = ConsoleWindow(_config(tmp_path))
    qtbot.addWidget(window)
    try:
        assert _drift_action(window).isEnabled() is True
        assert window._set_noise(_DRIFT) is True
        assert window._microscope.current_noise() == _DRIFT
        assert "drift set: (2.000, 0.000) nm/s" in window.statusBar().currentMessage()

        opened_on: list[TwinNoiseConfig] = []

        class _StubDialog:
            def __init__(self, *, current: TwinNoiseConfig, parent: object) -> None:
                opened_on.append(current)

            def exec(self) -> QDialog.DialogCode:
                return QDialog.DialogCode.Accepted

            def values(self) -> TwinNoiseConfig:
                return TwinNoiseConfig(drift_velocity_m_per_s=(0.0, 3e-10))

        monkeypatch.setattr(dialog_module, "DriftDialog", _StubDialog)
        window._on_edit_drift()
        assert opened_on == [_DRIFT]  # the dialog opens on what the twin has now
        assert window._microscope.current_noise().drift_velocity_m_per_s == (0.0, 3e-10)

        # A twin that refuses answers where Ok was pressed, not only in the status bar.
        warned: list[tuple[str, str]] = []
        window._warn = lambda title, text: warned.append((title, text))

        def _refuse(_noise: TwinNoiseConfig) -> None:
            raise AdapterError("cannot set the twin's noise: no")

        monkeypatch.setattr(window._microscope, "set_noise", _refuse)
        window._on_edit_drift()
        assert warned and warned[0][0] == "Drift" and "no" in warned[0][1]
        assert window._microscope.current_noise().drift_velocity_m_per_s == (0.0, 3e-10)
    finally:
        window.close()


def test_the_entry_is_greyed_out_on_a_backend_with_no_drift(qtbot, tmp_path: Path, monkeypatch):
    from autoacem.qtui import console as console_module

    class _Column:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            if name in {"set_noise", "current_noise"}:
                raise AttributeError(name)
            return getattr(self._inner, name)

    build = console_module.create_microscope
    monkeypatch.setattr(console_module, "create_microscope", lambda config: _Column(build(config)))
    window = ConsoleWindow(_config(tmp_path, name="qtui-no-drift"))
    qtbot.addWidget(window)
    try:
        assert _drift_action(window).isEnabled() is False
        window._on_edit_drift()
        assert "no drift to set" in window.statusBar().currentMessage()
        assert window._set_noise(_DRIFT) is False
    finally:
        window.close()
