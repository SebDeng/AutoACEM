"""The column's weather on the twin (DESIGN §3.36): the probe drifts with nothing written, the
focus creeps back after a move, and all of it is a function of the twin's clock and seed."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_weather import ProbeDrift, with_weather
from autoacem.config import TwinWeatherConfig, create_microscope, load_config
from autoacem.instrument.types import StagePosition
from autoacem.trial import twin_tools
from twin_world import TRIAL, UM, trial_twin

WEATHER = Path(__file__).resolve().parents[1] / "configs" / "twin-weather.yaml"
NM = 1e-9


def _weather() -> TwinWeatherConfig:
    weather = with_weather(load_config(TRIAL), WEATHER).backend.weather
    assert weather is not None
    return weather


def _weather_twin() -> TwinMicroscope:
    mic = create_microscope(with_weather(load_config(TRIAL), WEATHER))
    assert isinstance(mic, TwinMicroscope)
    return mic


def test_a_world_without_weather_holds_still() -> None:
    mic = trial_twin()
    before = mic._probe_aberrations()
    mic._advance_clock(3600.0)
    assert mic.weather_state() == {}
    assert mic._probe_aberrations() == before == mic._current_aberrations()


def test_the_drift_is_the_clocks_alone() -> None:
    """Whatever was asked before, and in what order, the drift at a time is the same."""
    one, two = ProbeDrift(_weather(), 7), ProbeDrift(_weather(), 7)
    late = one.at(5000.0)
    two.at(10.0)
    two.at(2000.0)
    assert two.at(5000.0) == late
    assert ProbeDrift(_weather(), 8).at(5000.0) != late


def test_a1_drifts_as_the_column_did() -> None:
    """With nothing written, A1 drifts 1.4-4.0 nm per 25-35 min on a column, about 2.6 nm in
    29 min. Over seeds, the twin's median is that."""
    weather = _weather()
    t0 = 600.0

    def moved(seed: int, minutes: float) -> float:
        drift = ProbeDrift(weather, seed)
        return abs(drift.at(t0 + 60.0 * minutes)["A1"] - drift.at(t0)["A1"]) / NM

    half_hour = [moved(s, 29.0) for s in range(200)]
    tune_to_stack = [moved(s, 11.0) for s in range(200)]
    assert 2.0 < float(np.median(half_hour)) < 3.2
    assert 1.0 < float(np.percentile(half_hour, 25)) and float(np.percentile(half_hour, 75)) < 4.5
    # A trial's tune to its stack, 11 min: about 1 nm, twice the pi/4 tolerance at 30 mrad.
    assert 0.7 < float(np.median(tune_to_stack)) < 1.4


def test_a_stigmator_reads_what_was_set_while_the_probe_drifts() -> None:
    mic = _weather_twin()
    mic.set_control_value("A1.x", 2.0 * NM)
    mic._advance_clock(1800.0)
    # The control reads its setting (DESIGN §3.42): not the corrector's hold, not the weather.
    assert mic.get_control_value("A1.x") == pytest.approx(2.0 * NM)
    setting = complex(mic.get_control_value("A1.x"), mic.get_control_value("A1.y"))
    held = complex(*(mic.corrector_state() or {}).get("A1", (0.0, 0.0)))
    assert mic._current_aberrations().a1_m == pytest.approx(setting + held)
    drift = complex(*mic.weather_state()["A1"])
    assert abs(drift) > 0.1 * NM
    assert mic._probe_aberrations().a1_m == pytest.approx(mic._current_aberrations().a1_m + drift)


def test_a_tableau_measures_the_drifted_probe() -> None:
    """probetune's gateway on the twin reads the probe the specimen meets, drift and all."""
    mic = _weather_twin()
    mic._advance_clock(1800.0)
    truth = twin_tools._probe_truth(mic)
    assert truth["A1"] == pytest.approx(mic._probe_aberrations().a1_m)
    assert truth["A1"] != pytest.approx(mic._current_aberrations().a1_m)


def test_a_reload_does_not_take_the_drift_back() -> None:
    """The drift is the column's, not the alignment file's."""
    mic = _weather_twin()
    mic._advance_clock(1200.0)
    before = mic.weather_state()
    mic.correct_aberration("A1", 5.0 * NM, 0.0)
    mic.reload_alignment()
    assert mic.weather_state() == before


def test_the_focus_creeps_back_after_a_move() -> None:
    weather = _weather()
    mic = _weather_twin()
    mic._advance_clock(100.0)
    still = ProbeDrift(weather, mic._config.seed)
    here = mic.get_stage()
    mic.move_stage(StagePosition(x=here.x + 2 * UM, y=here.y))
    arrived = mic.twin_time_s
    creep = mic.weather_state()["C1"][0] - still.at(arrived)["C1"].real
    assert creep == pytest.approx(weather.focus_settle_m, rel=1e-6)
    mic._advance_clock(weather.focus_settle_time_s)
    later = mic.twin_time_s
    creep = mic.weather_state()["C1"][0] - still.at(later)["C1"].real
    assert creep == pytest.approx(weather.focus_settle_m / math.e, rel=1e-6)


def test_the_overlay_merges_the_noise_and_refuses_what_the_twin_does_not_know(tmp_path) -> None:
    config = with_weather(load_config(TRIAL), WEATHER)
    noise = config.backend.noise
    assert noise.source_fwhm_m == load_config(TRIAL).backend.noise.source_fwhm_m
    assert noise.drift_settle_amplitude_m > 0.0
    bad = tmp_path / "bad.yaml"
    bad.write_text("weather:\n  probe_drift:\n    Q9: {speed_m_per_s: 1.0e-12, turn_s: 60.0}\n")
    with pytest.raises(ValueError, match="unknown drift term"):
        with_weather(load_config(TRIAL), bad)


def test_the_trial_s_world_carries_the_weather_and_still_holds_it_still() -> None:
    """The weather is on by default. The trial's world carries the overlay's
    values itself, and ``still`` takes them off for a test that pins one
    picture."""
    from autoacem.adapters.twin_weather import SPECIMEN_DRIFT_FIELDS, still

    shipped = load_config(TRIAL).backend
    overlaid = with_weather(load_config(TRIAL), WEATHER).backend
    assert shipped.weather is not None and shipped.weather == overlaid.weather
    for name in SPECIMEN_DRIFT_FIELDS:
        assert getattr(shipped.noise, name) == getattr(overlaid.noise, name)
    held = still(load_config(TRIAL)).backend
    assert held.weather is None and not held.noise.drifts_the_sample
    assert held.noise.source_fwhm_m == shipped.noise.source_fwhm_m
