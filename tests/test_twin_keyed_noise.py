"""Each kind of draw has its own stream (DESIGN §3.44, the model ``keyed_noise``): one more action
of another kind, or one more detector, no longer changes a frame's noise, and the same world run
the same way still draws the same."""

from __future__ import annotations

import numpy as np

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import ScanSettings

SCAN = ScanSettings(size_px=32, dwell_time_s=2e-6)


def _twin(**updates: object) -> TwinMicroscope:
    return TwinMicroscope(TwinBackendConfig(seed=3, **updates))  # type: ignore[arg-type]


def _haadf(frames) -> np.ndarray:
    return next(np.asarray(f.data) for f in frames if f.metadata.detector == "HAADF")


def test_another_detector_does_not_change_this_detectors_noise() -> None:
    alone, crowded = _twin(), _twin()
    first_alone = _haadf(alone.acquire_stem_frames(SCAN, ["HAADF"]))
    first_crowded = _haadf(crowded.acquire_stem_frames(SCAN, ["BF-S", "HAADF"]))
    assert np.array_equal(first_alone, first_crowded)
    # ... and the next frame's neither: each detector's stream counts its own draws.
    assert np.array_equal(
        _haadf(alone.acquire_stem_frames(SCAN, ["HAADF"])),
        _haadf(crowded.acquire_stem_frames(SCAN, ["HAADF"])),
    )


def test_two_frames_differ_and_a_replay_repeats_them() -> None:
    twin, replay = _twin(), _twin()
    a = _haadf(twin.acquire_stem_frames(SCAN, ["HAADF"]))
    b = _haadf(twin.acquire_stem_frames(SCAN, ["HAADF"]))
    assert not np.array_equal(a, b)
    assert np.array_equal(a, _haadf(replay.acquire_stem_frames(SCAN, ["HAADF"])))
    assert np.array_equal(b, _haadf(replay.acquire_stem_frames(SCAN, ["HAADF"])))


def test_with_the_model_off_one_shared_stream_as_before() -> None:
    off = {"keyed_noise": False}
    alone, crowded = _twin(models=off), _twin(models=off)
    _haadf(alone.acquire_stem_frames(SCAN, ["HAADF"]))
    _haadf(crowded.acquire_stem_frames(SCAN, ["BF-S", "HAADF"]))
    # The extra detector drew from the one stream, so the next HAADF frame differs.
    assert not np.array_equal(
        _haadf(alone.acquire_stem_frames(SCAN, ["HAADF"])),
        _haadf(crowded.acquire_stem_frames(SCAN, ["HAADF"])),
    )


def test_a_loaded_sample_starts_its_streams_afresh() -> None:
    twin = _twin()
    spec = twin.current_sample()
    first = _haadf(twin.acquire_stem_frames(SCAN, ["HAADF"]))
    assert twin._stream_calls == {"stem/HAADF": 1}
    twin.load_sample(spec)
    assert twin._stream_calls == {}  # the sample's own streams, from their first draw
    again = _haadf(twin.acquire_stem_frames(SCAN, ["HAADF"]))
    assert twin._stream_calls == {"stem/HAADF": 1} and again.shape == first.shape
