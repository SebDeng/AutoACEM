"""STEM detector levels (DESIGN §3.14.1): the gain and offset act on the counts, the electrons
follow the probe current, and a world that declares its level counts through the analogue chain.

Every number held here is a fact of the preset (``twin_facts``) with its record there.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters import twin_illumination, twin_levels, twin_start
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig, TwinNoiseConfig, create_microscope, load_config
from autoacem.errors import AdapterError, NotSupportedError
from autoacem.instrument.types import OpticalMode, ScanSettings, StagePosition

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"
UM = 1e-6


def _trial(**backend: object) -> TwinMicroscope:
    config = load_config(TRIAL)
    if backend:
        config = config.model_copy(
            update={"backend": config.backend.model_copy(update=backend)}
        )
    twin = create_microscope(config)
    assert isinstance(twin, TwinMicroscope)
    twin.set_column_valves(True)
    return twin


def _on_cap(twin: TwinMicroscope) -> None:
    cap = twin._sample.lamella_parts()[0]["cap"]
    twin.move_stage(StagePosition(x=(cap[0] + cap[2]) / 2, y=(cap[1] + cap[3]) / 2))
    twin.move_stage(StagePosition(z=twin.eucentric_z()))
    twin.set_field_of_view(0.2 * UM)


def _haadf(twin: TwinMicroscope, px: int = 128, dwell: float = 2e-6) -> np.ndarray:
    frame = twin.acquire_stem_frames(ScanSettings(size_px=px, dwell_time_s=dwell), ["HAADF"])[0]
    return np.asarray(frame.data, dtype=np.float64)


def test_the_model_is_on_by_default_and_says_what_it_does() -> None:
    twin = TwinMicroscope(TwinBackendConfig())
    assert twin.models.on("detector_levels")
    assert "DESIGN §3.14.1" in twin_levels.__doc__
    # every number the chain reads is a fact with its record
    for key in (
        "detector.gain_exponent",
        "detector.haadf.offset",
        "detector.haadf.dark_counts",
        "detector.haadf.counts_per_offset",
        "detector.haadf.counts_per_electron",
        "detector.haadf.read_noise_counts_us",
        "detector.haadf.fast_axis_lag1",
    ):
        assert twin.facts.fact(key).source.strip()


def test_the_cap_reads_the_facility_level_on_the_vacuum_s_dark_level() -> None:
    twin = _trial()
    _on_cap(twin)
    frame = twin.acquire_stem_frames(ScanSettings(size_px=128, dwell_time_s=2e-6), ["HAADF"])[0]
    # The levels that drew the counts are the twin's to know, not the frame's (DESIGN §3.42).
    assert "detector_levels" not in frame.metadata.extra
    record = twin.frame_truth(frame)["detector_levels"]
    assert record["analogue"] is True and record["dark_counts"] == pytest.approx(1450.0)
    data = np.asarray(frame.data, dtype=np.float64)
    # The cap at the reference gain 33: the twin's chosen 21000 above the vacuum, inside the
    # column's range at that gain (14650 to 47550 above the vacuum: DESIGN §3.35), on the column's
    # vacuum level. (stemfocus's 21000 is a raw mean at gain 26.)
    assert float(np.median(data)) - 1450.0 == pytest.approx(21000.0, rel=0.1)


def test_the_electron_calibration_is_the_declared_world_s() -> None:
    # One HAADF, one calibration: the counts per electron an electron-counting world converts an
    # offset's shift with are the ones the trial's declared world counts at (gain 33, 2 us).
    twin = _trial()
    _on_cap(twin)
    frame = twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=2e-6), ["HAADF"])[0]
    chain = twin.frame_truth(frame)["detector_levels"]["counts_per_electron"]
    assert chain == pytest.approx(twin.facts.value("detector.haadf.counts_per_electron"), rel=0.01)


def test_the_cap_s_noise_above_the_dark_is_the_column_s() -> None:
    # At 87.5 pA and 2 us the cap's 284 electrons a pixel, through the HAADF's lag, reproduce
    # the noise stemfocus measured on the cap: 7.46e-4 contrast^2 about a raw mean of 21000
    # that sat on 8335 counts of dark (sim_pt_cap.toml), sd 4.5 % above it.
    twin = _trial()
    _on_cap(twin)
    twin.set_defocus(1e-6)  # far from focus: the grain washes out, and the noise is what is left
    data = _haadf(twin, px=256)
    relative = float(data.std()) / (float(data.mean()) - 1450.0)
    column = math.sqrt(7.46e-4) * 21000.0 / (21000.0 - 8335.0)
    assert relative == pytest.approx(column, rel=0.2)


def test_the_gain_scales_the_level_and_a_high_gain_saturates() -> None:
    twin = _trial()
    _on_cap(twin)
    at_33 = float(np.median(_haadf(twin))) - 1450.0
    twin.set_detector_gain("HAADF", 26.0)
    at_26 = float(np.median(_haadf(twin))) - 1450.0
    exponent = twin.facts.value("detector.gain_exponent")
    assert at_26 / at_33 == pytest.approx((26.0 / 33.0) ** exponent, rel=0.05)
    # A gain well above the reference saturates the cap, as gain 33 saturated 45 % of a 120 kx
    # Pt-edge frame on the column (stemfocus's 80 kV profile, lines 31-32).
    twin.set_detector_gain("HAADF", 45.0)
    data = _haadf(twin)
    assert float(np.mean(data >= 65535)) > 0.5


def test_the_offset_is_a_named_control_that_moves_the_dark_level() -> None:
    twin = _trial()
    assert twin.get_control_value("detector_offset.HAADF") == pytest.approx(-1.752)
    twin.set_column_valves(False)  # no beam: the frame is the dark level and its read noise
    dark = _haadf(twin)
    assert float(dark.mean()) == pytest.approx(1450.0, abs=2.0)
    twin.set_control_value("detector_offset.HAADF", -1.32)
    assert twin.get_control_value("detector_offset.HAADF") == pytest.approx(-1.32)
    # About 8335 counts of dark at offset -1.32
    assert float(_haadf(twin).mean()) == pytest.approx(8335.0, abs=5.0)
    # a level below zero clips the noise floor to zero
    twin.set_control_value("detector_offset.HAADF", -1.9)
    assert float(_haadf(twin).max()) == 0.0
    with pytest.raises(NotSupportedError, match="detector_offset.HAADF"):
        twin.get_control_value("detector_offset.HAADFX")


def test_the_panther_s_offset_is_refused_outside_the_api_s_range() -> None:
    twin = _trial()
    assert twin.get_control_value("detector_offset.DF-S") == 0.0
    twin.set_control_value("detector_offset.DF-S", -5e-5)
    assert twin.get_control_value("detector_offset.DF-S") == pytest.approx(-5e-5)
    with pytest.raises(AdapterError, match="outside"):
        twin.set_control_value("detector_offset.BF-S", 0.1)
    with pytest.raises(AdapterError, match="not a number"):
        twin.set_control_value("detector_offset.HAADF", float("nan"))
    assert twin.get_control_value("detector_offset.BF-S") == 0.0


def test_the_read_noise_is_averaged_by_the_dwell() -> None:
    twin = _trial()
    twin.set_column_valves(False)
    for dwell, want in ((2e-6, 6.85), (8e-6, 6.85 / 2.0)):
        assert float(_haadf(twin, px=256, dwell=dwell).std()) == pytest.approx(want, rel=0.1)
    frame = twin.acquire_stem_frames(ScanSettings(size_px=256, dwell_time_s=5e-6), ["BF-S"])[0]
    data = np.asarray(frame.data, dtype=np.float64)
    # Measured: BF-S dark 5200-5770. The whole detector is the mean of its eight segments (sd 19.5
    # = 55 / sqrt(8) at 2 us), so a segment's sd 36 at 5 us is 36 / sqrt(8) = 12.7 on the whole
    # BF-S.
    assert 5200.0 <= float(data.mean()) <= 5770.0
    assert float(data.std()) == pytest.approx(36.0 / math.sqrt(8.0), rel=0.15)
    # A segment channel keeps the segment's noise: 55 at 2 us, 36 at 5 us.
    segment = twin_levels.channel(twin.facts, "BF-S/Inner1")
    assert twin_levels.read_noise_counts(segment, 5e-6) == pytest.approx(36.0, rel=0.1)
    whole = twin_levels.channel(twin.facts, "BF-S")
    assert twin_levels.read_noise_counts(whole, 2e-6) == pytest.approx(19.5, rel=0.05)


def test_the_noise_and_the_level_follow_the_probe_current() -> None:
    twin = _trial()
    _on_cap(twin)
    high = _haadf(twin, px=256)
    twin.set_probe_current(twin.current_probe_current() / 4.0)
    low = _haadf(twin, px=256)
    level_high, level_low = high.mean() - 1450.0, low.mean() - 1450.0
    assert level_low / level_high == pytest.approx(0.25, rel=0.05)
    # a quarter of the electrons: twice the relative shot noise
    ratio = (low.std() / level_low) / (high.std() / level_high)
    assert ratio == pytest.approx(2.0, rel=0.15)


def test_the_fast_axis_lag_correlates_neighbours_along_the_scan_only() -> None:
    levels = twin_levels.Levels(
        analogue=True,
        gain_factor=1.0,
        counts_per_electron=50.0,
        shift_counts=1000.0,
        read_noise_counts=0.0,
        lag1=0.23,
    )
    counts = twin_levels.analogue_counts(np.full((256, 256), 200.0), levels, np.random.default_rng(1))
    d = counts - counts.mean()

    def lag(a: np.ndarray, b: np.ndarray) -> float:
        return float((a * b).mean() / d.var())

    assert lag(d[:, 1:], d[:, :-1]) == pytest.approx(0.23, abs=0.03)
    assert abs(lag(d[1:, :], d[:-1, :])) < 0.03


def test_a_world_that_counts_electrons_is_unchanged_at_its_defaults() -> None:
    settings = ScanSettings(size_px=64, dwell_time_s=2e-6)
    # The cold FEG's fall (DESIGN §3.46) moves the counted current, and only the levels model
    # counts it: pinned off in both.
    on = TwinMicroscope(TwinBackendConfig(seed=3, models={"cold_feg": False}))
    off = TwinMicroscope(
        TwinBackendConfig(seed=3, models={"detector_levels": False, "cold_feg": False})
    )
    a = on.acquire_stem_frames(settings, ["HAADF", "BF-S"])
    b = off.acquire_stem_frames(settings, ["HAADF", "BF-S"])
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x.data, y.data)
    assert on.frame_truth(a[0])["detector_levels"]["analogue"] is False
    assert "detector_levels" not in a[0].metadata.extra
    assert "detector_levels" not in off.frame_truth(b[0])
    assert "detector_levels" not in b[0].metadata.extra


def test_on_a_world_that_counts_electrons_the_gain_and_offset_still_act() -> None:
    settings = ScanSettings(size_px=64, dwell_time_s=2e-6)
    base = TwinMicroscope(TwinBackendConfig(seed=3))
    gained = TwinMicroscope(TwinBackendConfig(seed=3))
    exponent = float(base.facts.value("detector.gain_exponent"))
    gained.set_detector_gain("HAADF", 33.0 * 2 ** (1 / exponent))  # twice the counts per electron
    a = base.acquire_stem_frames(settings, ["HAADF"])[0].data.astype(float)
    b = gained.acquire_stem_frames(settings, ["HAADF"])[0].data.astype(float)
    assert b.sum() / a.sum() == pytest.approx(2.0, rel=0.01)
    shifted = TwinMicroscope(TwinBackendConfig(seed=3))
    shifted.set_control_value("detector_offset.HAADF", -1.752 + 0.1)
    c = shifted.acquire_stem_frames(settings, ["HAADF"])[0].data.astype(float)
    # 0.1 of offset is 1594 of the column's counts, in electrons at the declared world's counts
    # per electron at 2 us (21.8 at 73.2)
    per_e = float(base.facts.value("detector.haadf.counts_per_electron"))
    per_offset = float(base.facts.value("detector.haadf.counts_per_offset"))
    assert float((c - a).mean()) == pytest.approx(per_offset * 0.1 / per_e, abs=0.6)


def test_the_noise_block_does_not_count_the_analogue_detector_twice() -> None:
    # A world that declares its level and also sets the noise block's response: the analogue chain
    # is the whole detector, so its vacuum stays at the HAADF's dark level and its read noise is
    # drawn once.
    twin = _trial(noise=TwinNoiseConfig(detector_offset_counts=1450.0, readout_noise_counts=6.85))
    twin.set_column_valves(False)
    dark = _haadf(twin, px=256)
    assert float(dark.mean()) == pytest.approx(1450.0, abs=2.0)
    assert float(dark.std()) == pytest.approx(6.85, rel=0.1)


def test_the_model_pinned_off_is_the_old_twin() -> None:
    twin = _trial(models={"detector_levels": False})
    _on_cap(twin)
    twin.set_detector_gain("HAADF", 20.0)
    twin.set_control_value("detector_offset.HAADF", -1.32)  # state, as the gain is
    data = _haadf(twin)
    # the gain and the offset do nothing and the cap sits on nothing
    assert float(np.median(data)) == pytest.approx(21000.0, rel=0.1)
    frame = twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), ["HAADF"])[0]
    assert "detector_levels" not in twin.frame_truth(frame)
    assert "detector_levels" not in frame.metadata.extra


def test_a_start_draws_the_offset_and_the_twin_reads_it() -> None:
    twin = create_microscope(load_config(TRIAL))  # nothing written before the start
    offsets = {twin_start.draw(seed, twin).haadf_offset for seed in range(60)}
    assert all(-1.752 <= o <= -1.32 for o in offsets) and len(offsets) > 30
    start = twin_start.begin(twin, 4)
    assert twin.get_control_value("detector_offset.HAADF") == pytest.approx(start.haadf_offset)
    assert twin.write_log() == []


def test_a_begun_start_s_offset_gain_and_current_act_on_the_counts() -> None:
    # The start draws the HAADF's offset and gain and the probe current; with the model on each
    # moves the counts the trial's tools read (DESIGN §3.14.1, §3.39).
    twin = create_microscope(load_config(TRIAL))
    assert isinstance(twin, TwinMicroscope)
    start = twin_start.begin(twin, 4)
    reference = float(twin._config.detector_gain)
    built = float(twin._built_config.probe_current_a)
    exponent = float(twin.facts.value("detector.gain_exponent"))
    # The drawn current is the trial's STEM preset's, and the spot and C2 the start leaves move
    # it by the column's table (DESIGN §3.45).
    table = twin_illumination.factor(twin.facts, twin._illumination(), twin._illumination_anchor)
    current = twin.current_probe_current()
    assert current == pytest.approx(start.probe_current_pa * 1e-12 * table, rel=1e-3)
    expected = twin_levels.gain_factor(start.haadf_gain, reference, exponent) * (current / built)
    assert expected < 0.8  # the seed is one whose start dims the cap, so the test can tell
    twin.set_optical_mode(OpticalMode.STEM)
    twin.set_detector_inserted("HAADF", True)
    # The start holds the valves closed: the frame is the dark level at the drawn offset.
    dark = twin_levels.dark_counts(twin_levels.channel(twin.facts, "HAADF"), start.haadf_offset)
    assert float(_haadf(twin).mean()) == pytest.approx(dark, abs=3.0)
    twin.set_screen_inserted(False)
    twin.set_column_valves(True)
    twin.unblank_beam()
    _on_cap(twin)
    drawn = float(np.median(_haadf(twin))) - dark
    twin.set_detector_gain("HAADF", reference)
    twin.set_probe_current(built)
    full = float(np.median(_haadf(twin))) - dark
    assert drawn / full == pytest.approx(expected, rel=0.05)
