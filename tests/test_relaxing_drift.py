"""A drift that changes with time: the relaxing trajectory."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters import twin_noise
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig, TwinNoiseConfig
from autoacem.instrument.types import ScanSettings

#: 100 nm/s of excess velocity relaxing over 50 ms: a frame of 64 rows at
#: 50 us dwell spans 0.2 s, four time constants, so the shear it puts in the
#: frame is large at the start of the transient and gone after a second.
_RELAXING = TwinNoiseConfig(drift_relaxing_velocity_m_per_s=(1e-7, 0.0), drift_relaxation_time_s=0.05)
_FRAME = ScanSettings(size_px=64, dwell_time_s=5e-5)


def test_the_relaxing_term_is_the_distance_the_excess_velocity_has_travelled() -> None:
    config = TwinNoiseConfig(drift_relaxing_velocity_m_per_s=(2e-9, -1e-9), drift_relaxation_time_s=0.5)
    offsets = twin_noise.row_offsets_m(config, rows=4, row_time_s=0.5, t_start_s=1.0)
    t = 1.0 + 0.5 * np.arange(4)
    travelled = 0.5 * (1.0 - np.exp(-t / 0.5))
    assert offsets[:, 0] == pytest.approx(2e-9 * travelled)
    assert offsets[:, 1] == pytest.approx(-1e-9 * travelled)
    # The clock starts when the block was set, and nothing has moved before it.
    later = twin_noise.row_offsets_m(config, rows=4, row_time_s=0.5, t_start_s=1.0, trajectory_start_s=1.0)
    assert later[:, 0] == pytest.approx(2e-9 * 0.5 * (1.0 - np.exp(-(t - 1.0) / 0.5)))
    before = twin_noise.row_offsets_m(config, rows=2, row_time_s=0.5, t_start_s=0.0, trajectory_start_s=5.0)
    assert np.array_equal(before, np.zeros((2, 2)))
    # It adds to the constant drift, and the total distance is v_r * tau.
    both = config.model_copy(update={"drift_velocity_m_per_s": (1e-9, 0.0)})
    combined = twin_noise.row_offsets_m(both, rows=4, row_time_s=0.5, t_start_s=1.0)
    assert combined[:, 0] == pytest.approx(offsets[:, 0] + 1e-9 * t)
    far = twin_noise.row_offsets_m(config, rows=1, row_time_s=1.0, t_start_s=1e4)[0]
    assert far == pytest.approx([2e-9 * 0.5, -1e-9 * 0.5])


def test_a_relaxing_drift_alone_moves_the_sample_and_the_defaults_leave_it_off() -> None:
    assert TwinNoiseConfig().drift_relaxing_velocity_m_per_s == (0.0, 0.0)
    assert TwinNoiseConfig().drift_relaxation_time_s == 60.0
    assert TwinNoiseConfig().is_off
    assert _RELAXING.drifts_the_sample and _RELAXING.moves_the_raster and not _RELAXING.is_off
    with pytest.raises(ValueError):
        TwinNoiseConfig(drift_relaxation_time_s=0.0)


def test_set_noise_starts_the_transient_at_the_moment_it_is_called() -> None:
    """A drift set from config starts at t = 0; one set at runtime starts then, as after a change of heat load."""
    # Two seconds apart the cold FEG's current differs (DESIGN §3.46): pinned off, so the
    # frames can be the same.
    held = {"cold_feg": False}
    loaded = TwinMicroscope(
        TwinBackendConfig(seed=3, sample="au_holey", noise=_RELAXING, models=held)
    )
    switched = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey", models=held))
    late = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey", noise=_RELAXING, models=held))
    try:
        for twin in (loaded, switched, late):
            twin.set_field_of_view(2e-7)
        assert loaded._noise_set_at_s == 0.0
        switched._advance_clock(2.0)
        late._advance_clock(2.0)
        switched.set_noise(_RELAXING)
        assert switched._noise_set_at_s == switched.twin_time_s == 2.0
        (a,) = loaded.acquire_stem_frames(_FRAME, ["HAADF"])
        (b,) = switched.acquire_stem_frames(_FRAME, ["HAADF"])
        (c,) = late.acquire_stem_frames(_FRAME, ["HAADF"])
        # The same transient two seconds apart on the twin's clock: the same frame.
        assert np.array_equal(a.data, b.data)
        # The loaded block's transient is over by then: a different, unsheared frame.
        assert late._noise_set_at_s == 0.0
        assert not np.array_equal(a.data, c.data)
    finally:
        loaded.close()
        switched.close()
        late.close()
