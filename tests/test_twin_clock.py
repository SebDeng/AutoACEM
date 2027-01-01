"""The twin keeps its own time: what the instrument would have spent."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import SampleSpec, TwinBackendConfig, TwinClockConfig
from autoacem.errors import AdapterError
from autoacem.instrument.types import BeamShift, ScanRegion, ScanSettings, StagePosition

_SCAN = ScanSettings(size_px=32, dwell_time_s=1e-6)
# Every overhead non-zero, so a clock that moved when it should not have
# moved cannot hide behind a zero.
_CLOCK = TwinClockConfig(acquire_overhead_s=0.4, stage_settle_s=0.3, optics_settle_s=0.05)


def _twin(**updates: object) -> TwinMicroscope:
    # The clock block's own rows: the column's action times (model action_time, DESIGN §3.43)
    # are tests/test_twin_action_time.py's, and pinned off here.
    updates.setdefault("models", {"action_time": False})
    return TwinMicroscope(TwinBackendConfig(seed=5, **updates))  # type: ignore[arg-type]


def test_a_fresh_twin_starts_at_zero_and_only_beam_time_is_charged_by_default() -> None:
    """The overheads are unmeasured, so they are zero and say so."""
    assert TwinClockConfig().acquire_overhead_s == 0.0
    assert TwinClockConfig().stage_settle_s == 0.0
    assert TwinClockConfig().optics_settle_s == 0.0
    assert TwinBackendConfig().clock == TwinClockConfig()

    twin = _twin()
    assert twin.twin_time_s == 0.0
    twin.set_defocus(1e-6)
    twin.move_stage(StagePosition(x=1e-6))
    assert twin.twin_time_s == 0.0
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert twin.twin_time_s == pytest.approx(32 * 32 * 1e-6)  # beam time is physics


def test_every_event_advances_the_clock_by_its_row_of_the_table() -> None:
    twin = _twin(clock=_CLOCK)

    twin.set_field_of_view(1e-6)
    assert twin.twin_time_s == pytest.approx(0.05)
    twin.set_defocus(2e-6)
    assert twin.twin_time_s == pytest.approx(0.10)
    twin.set_camera_length(0.270)
    assert twin.twin_time_s == pytest.approx(0.15)
    twin.set_control_value("A1.x", 1e-9)
    assert twin.twin_time_s == pytest.approx(0.20)
    twin.set_beam_shift(BeamShift(x=1e-9))
    assert twin.twin_time_s == pytest.approx(0.25)
    # C1 is defocus: one write, one settle, never two.
    twin.set_control_value("C1", 3e-6)
    assert twin.twin_time_s == pytest.approx(0.30)

    twin.move_stage(StagePosition(x=1e-6))
    assert twin.twin_time_s == pytest.approx(0.60)

    twin.park_beam(BeamShift(x=2e-9), 0.02)
    assert twin.twin_time_s == pytest.approx(0.62)
    twin.unpark_beam()
    assert twin.twin_time_s == pytest.approx(0.62)  # releasing the probe costs nothing

    before = twin.twin_time_s
    twin.acquire_stem_frames(_SCAN, ["HAADF", "DF-S", "BF-S"])
    # One raster is one stop of instrument time, however many detectors read it.
    assert twin.twin_time_s - before == pytest.approx(32 * 32 * 1e-6 + 0.4)


def test_a_region_scan_is_charged_for_the_pixels_it_sweeps() -> None:
    twin = _twin(clock=TwinClockConfig(acquire_overhead_s=0.4))
    settings = ScanSettings(
        size_px=32,
        dwell_time_s=1e-6,
        region=ScanRegion(left=0.0, top=0.0, width=0.5, height=0.25),
    )
    twin.acquire_stem_frames(settings, ["HAADF"])
    assert twin.twin_time_s == pytest.approx(16 * 8 * 1e-6 + 0.4)


def test_the_clock_is_independent_of_time_scale() -> None:
    """time_scale paces sleeps for a human; the clock is physics."""
    instant = _twin(clock=_CLOCK, time_scale=0.0)
    paced = _twin(clock=_CLOCK, time_scale=0.1)
    for twin in (instant, paced):
        twin.set_defocus(1e-6)
        twin.move_stage(StagePosition(x=1e-6))
        twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert instant.twin_time_s == pytest.approx(paced.twin_time_s)
    assert instant.twin_time_s == pytest.approx(0.05 + 0.3 + 32 * 32 * 1e-6 + 0.4)


def test_a_refused_write_costs_no_instrument_time() -> None:
    """Nothing moved, so nothing was spent: the column never left its state."""
    twin = _twin(clock=_CLOCK)
    twin.set_defocus(1e-6)
    before = twin.twin_time_s
    with pytest.raises(AdapterError, match="field of view"):
        twin.set_field_of_view(1.0)  # a metre: far outside the execution range
    with pytest.raises(AdapterError, match="camera length"):
        twin.set_camera_length(10.0)
    assert twin.twin_time_s == pytest.approx(before)


def test_frames_carry_the_time_at_the_start_of_the_acquisition() -> None:
    twin = _twin(clock=TwinClockConfig(acquire_overhead_s=0.4))
    (first,) = twin.acquire_stem_frames(_SCAN, ["HAADF"])
    (second,) = twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert first.metadata.extra["twin_time_s"] == pytest.approx(0.0)
    step = 32 * 32 * 1e-6 + 0.4
    assert second.metadata.extra["twin_time_s"] == pytest.approx(step)
    assert twin.twin_time_s == pytest.approx(2 * step)
    # The wall clock is still there, beside it, and is a different quantity.
    assert first.metadata.acquired_at <= second.metadata.acquired_at


def test_the_snapshot_records_the_clock_and_restore_does_not_move_it() -> None:
    # Every overhead is charged here, so a restore that drove the public
    # setters (defocus, FOV, camera length, beam shift, stage) would show.
    twin = _twin(clock=_CLOCK)
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    snap = twin.snapshot()
    recorded = snap.extra["twin_time_s"]
    assert recorded == pytest.approx(twin.twin_time_s)
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    later = twin.twin_time_s
    twin.restore(snap)
    # Time is recorded, never restored: a column cannot go back to Tuesday.
    assert twin.twin_time_s == pytest.approx(later)
    assert twin.twin_time_s > recorded


def test_load_sample_does_not_reset_the_clock() -> None:
    twin = _twin(clock=_CLOCK)
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    before = twin.twin_time_s
    twin.load_sample(SampleSpec(kind="au_holey", seed=1))
    assert twin.twin_time_s == pytest.approx(before)  # a new sample, at a later time


def test_the_dose_ledger_keeps_its_own_semantics() -> None:
    """A park's dwell now advances the clock; nothing else about dose changes."""
    twin = _twin()
    twin.park_beam(BeamShift(x=1e-9), 0.05)
    assert twin.dose_ledger() == {"points": 1, "scans": 0}
    assert twin.twin_time_s == pytest.approx(0.05)
    twin.unpark_beam()
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert twin.dose_ledger() == {"points": 1, "scans": 0}  # dose_from_imaging is off
    assert np.isfinite(twin.twin_time_s)
