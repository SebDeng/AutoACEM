"""The probe current is a runtime parameter of the twin: the door, and who forwards it."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import HybridBackendConfig, TwinBackendConfig
from autoacem.errors import AdapterError
from autoacem.events import EventBus
from autoacem.instrument.types import DiffractionSettings
from autoacem.recipes.engine import ModeLockedMicroscope


def _wave_config(**updates: object) -> TwinBackendConfig:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (3, 2),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "ht_v": 80e3,
        "aperture_rad": 30e-3,
        "smatrix_interpolation": 2,
    }
    values.update(updates)
    return TwinBackendConfig(**values)  # type: ignore[arg-type]


_EXPOSURE = DiffractionSettings(camera="EMPAD", exposure_s=1e-3)


def test_the_door_changes_the_next_patterns_counts_and_leaves_the_rest_alone() -> None:
    bus = EventBus()
    seen: list[dict] = []
    bus.subscribe(lambda event: seen.append(event.payload) if event.kind == "command" else None)
    twin = TwinMicroscope(_wave_config(), bus)
    try:
        twin.set_field_of_view(2e-9)
        twin.set_defocus(0.0)
        assert twin.current_probe_current() == pytest.approx(30e-12)  # the shipped placeholder
        before = twin._config
        low = twin.acquire_diffraction(_EXPOSURE)
        twin.set_probe_current(60e-12)
        high = twin.acquire_diffraction(_EXPOSURE)
        assert twin.current_probe_current() == pytest.approx(60e-12)
        # Twice the current is twice the electrons is twice the counts: 1 ms at
        # 30 pA is 1.9e5 electrons, so shot noise on the total is 0.2 %.
        assert float(high.data.sum()) == pytest.approx(2.0 * float(low.data.sum()), rel=0.02)
        # Each frame says what it was made from, so its dose can be recovered.
        assert low.metadata.extra["probe_current_a"] == pytest.approx(30e-12)
        assert high.metadata.extra["probe_current_a"] == pytest.approx(60e-12)
        # Everything but the current is what it was.
        assert twin._config.model_copy(update={"probe_current_a": before.probe_current_a}) == before
        assert any(
            p.get("name") == "set_probe_current"
            and p.get("probe_current_a") == pytest.approx(60e-12)
            for p in seen
        )
    finally:
        twin.close()


def test_a_non_positive_current_is_refused_by_the_configs_own_rule_and_changes_nothing() -> None:
    twin = TwinMicroscope(_wave_config())
    try:
        for bad in (0.0, -1e-12):
            with pytest.raises(AdapterError, match="probe current"):
                twin.set_probe_current(bad)
            assert twin.current_probe_current() == pytest.approx(30e-12)
    finally:
        twin.close()


def test_the_hybrid_forwards_the_door_to_its_twin_and_the_proxy_does_not_offer_it() -> None:
    inner = TwinMicroscope(TwinBackendConfig(seed=1))
    wave = TwinMicroscope(_wave_config())
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fakes"), inner=inner, twin=wave)
    try:
        wave.set_field_of_view(2e-9)
        hybrid.set_probe_current(45e-12)
        assert hybrid.current_probe_current() == pytest.approx(45e-12)
        assert wave.current_probe_current() == pytest.approx(45e-12)
        frame = hybrid.acquire_diffraction(_EXPOSURE)
        assert frame.metadata.extra["probe_current_a"] == pytest.approx(45e-12)
        assert frame.metadata.extra["source"] == "hybrid"
        assert np.isfinite(frame.data).all()
    finally:
        hybrid.close()
    # A recipe DECLARES the current it believes in (its params, the run summary);
    # it does not set the instrument's from inside its own run, for the reason
    # load_sample and set_noise are not forwarded either (DESIGN section 3.13).
    proxy = ModeLockedMicroscope(TwinMicroscope(_wave_config()))
    assert not hasattr(proxy, "set_probe_current")
    assert not hasattr(proxy, "current_probe_current")
