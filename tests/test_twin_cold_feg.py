"""The cold FEG's emission and beam current fall after a flash, and a flash brings them back
(DESIGN §3.46, the model ``cold_feg``), held to readings of a cold-FEG column."""

from __future__ import annotations

import json
import math

import pytest

from autoacem.adapters import twin_emission, twin_facts
from autoacem.adapters.gui_twin import TwinGuiServer
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from twin_world import trial_twin

FACTS = twin_facts.resolve(twin_facts.DEFAULT_PRESET)
HOUR = 3600.0
PA = 1e-12


def _gun(beam_na: float, emission_ua: float, *, tau_h: float = 9.5, t_h: float = 22.0):
    return twin_emission.Gun(0.0, beam_na, emission_ua, tau_h * HOUR, t_h * HOUR)


def test_the_fall_follows_the_measured_readings() -> None:
    # The beam current after two flashes, by its value at the flash (nA): hours since, and the
    # reading. Within 6 % at T = 22 h, the middle of the span.
    flashes = {
        14.1: [(4.22, 13.4), (10.0, 12.0), (11.0, 11.1), (12.1, 9.9)],
        14.2: [(3.55, 13.9), (6.55, 13.0), (7.13, 12.5), (7.65, 12.2)],
    }
    for start, readings in flashes.items():
        gun = _gun(start, 6.2)
        for hours, nA in readings:
            assert twin_emission.beam_current_na(FACTS, gun, hours * HOUR) == pytest.approx(
                nA, rel=0.06
            )
    # The emission, from 6.2 and from 6.9 uA: within 7 % at tau = 9.5 h.
    for start, hours, ua in ((6.2, 3.55, 4.3), (6.2, 6.55, 3.2), (6.2, 7.65, 2.7), (6.9, 10.0, 2.4)):
        assert twin_emission.emission_ua(_gun(14.2, start), hours * HOUR) == pytest.approx(
            ua, rel=0.07
        )
    # Advised at 2.4 and ~2.9 uA, not at 3.2.
    assert twin_emission.advised(FACTS, _gun(14.2, 2.9), 0.0)
    assert not twin_emission.advised(FACTS, _gun(14.2, 3.2), 0.0)


def test_the_probe_current_falls_with_the_gun_and_a_flash_restores_it() -> None:
    twin = trial_twin(weather=True)  # the trial's world as it runs, weather and gun
    gui = TwinGuiServer(microscope=twin, steps=1)
    start = twin.gun_reading()
    assert start is not None and start["hours_since_flash"] == pytest.approx(4.5)
    assert not start["advised"] and twin.current_probe_current() == pytest.approx(87.5 * PA)
    twin._advance_clock(6 * HOUR)
    later = twin.gun_reading()
    assert later is not None and later["advised"]  # the emission under 3 uA by 10.5 h
    assert twin.current_probe_current() == pytest.approx(
        87.5 * PA * later["beam_current_na"] / start["beam_current_na"], rel=1e-9
    )
    assert "Low T flashing is advised" in gui("read_text", {"window": gui.names.gun_window})
    assert json_value(gui("get_control", {"name": gui.names.flash_advised_control})) is True
    twin.set_column_valves(False)
    assert '"success"' in gui("gun_flash", {"go": True})
    after = twin.gun_reading()
    assert after is not None and not after["advised"] and after["hours_since_flash"] == 0.0
    low, high = FACTS.value("gun.flash_beam_current_na")
    assert low <= after["beam_current_na"] <= high
    assert twin.current_probe_current() == pytest.approx(
        87.5 * PA * after["beam_current_na"] / start["beam_current_na"], rel=1e-9
    )
    # The same world flashes to the same gun: the flash has a stream of its own.
    again = trial_twin(weather=True)
    again._advance_clock(6 * HOUR)
    again.flash_gun()
    assert again._gun is not None and twin._gun is not None
    assert (again._gun.beam_na, again._gun.emission_ua) == (twin._gun.beam_na, twin._gun.emission_ua)


def json_value(text: str) -> object:
    return json.loads(text)["value"]


def test_a_door_sets_the_gun_by_the_emission_it_shows() -> None:
    twin = trial_twin(weather=True)
    before = twin.current_probe_current()
    twin.set_gun(emission_ua=3.1)
    gun = twin.gun_reading()
    assert gun is not None and gun["emission_ua"] == pytest.approx(3.1) and not gun["advised"]
    assert twin._gun is not None
    hours = twin._gun.emission_decay_s / HOUR * math.log(twin._gun.emission_ua / 3.1)
    assert gun["hours_since_flash"] == pytest.approx(hours)
    assert twin.current_probe_current() < before  # later after the flash: less current
    twin.set_gun(advised=True)
    assert twin.gun_reading()["advised"]  # type: ignore[index]
    twin.flash_gun()
    assert not twin.gun_reading()["advised"]  # type: ignore[index]
    with pytest.raises(Exception, match="positive"):
        twin.set_gun(emission_ua=-1.0)


def test_each_world_draws_its_own_fall() -> None:
    falls = {
        seed: TwinMicroscope(TwinBackendConfig(seed=seed))._gun.beam_decay_s  # type: ignore[union-attr]
        for seed in range(1, 6)
    }
    low, high = FACTS.value("gun.beam_current_decay_h")
    assert all(low * HOUR <= v <= high * HOUR for v in falls.values())
    assert len(set(falls.values())) == len(falls)
    assert TwinMicroscope(TwinBackendConfig(seed=3))._gun == TwinMicroscope(  # type: ignore[union-attr]
        TwinBackendConfig(seed=3)
    )._gun


def test_with_the_model_off_the_current_holds_and_the_panel_keeps_its_words() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=1, models={"cold_feg": False}))
    declared = twin.current_probe_current()
    twin._advance_clock(10 * HOUR)
    assert twin.gun_reading() is None and twin.current_probe_current() == declared
    gui = TwinGuiServer(microscope=twin, steps=1)
    assert "Emission 4.2" in gui("read_text", {"window": gui.names.gun_window})
