"""Segment names are detector names: five frames in one call, whole = sum of parts."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig, find_segment
from autoacem.errors import NotSupportedError
from autoacem.instrument.types import ScanSettings
from autoacem.physics.aberrations import Aberrations

_QUADRANTS = ["BF-S/Inner1", "BF-S/Inner2", "BF-S/Inner3", "BF-S/Inner4"]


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
        "smatrix_cache_dir": None,
    }
    values.update(updates)
    return TwinBackendConfig(**values)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def twin() -> TwinMicroscope:
    scope = TwinMicroscope(_wave_config())
    scope.set_defocus(0.0)
    scope.set_field_of_view(2e-9)
    return scope


def test_five_frames_come_back_in_the_order_they_were_asked_for(
    twin: TwinMicroscope,
) -> None:
    settings = ScanSettings(size_px=32, dwell_time_s=10e-6)
    names = ["HAADF", *(f"DF-S/Inner{i}" for i in range(1, 5))]
    frames = twin.acquire_stem_frames(settings, names)
    assert [f.metadata.detector for f in frames] == names
    assert all(f.data.shape == (32, 32) for f in frames)
    # A quadrant of DF-S's inner ring, inside the 30 mrad disc, carries far
    # more beam than the HAADF does. (A BF-S/Inner quadrant is (5/30)^2 / 4
    # of the disc on the stand-in split, too little to tell from HAADF.)
    assert float(frames[1].data.mean()) > 3.0 * float(frames[0].data.mean())


def test_a_whole_detector_is_the_sum_of_its_segments(twin: TwinMicroscope) -> None:
    """Summed BEFORE the counts are drawn, exactly as a detector's wiring does."""
    settings = ScanSettings(size_px=32, dwell_time_s=10e-6)
    whole = twin.render_ideal(settings, detector="BF-S")
    parts = sum(
        twin.render_ideal(settings, detector=name)
        for ring in ("Inner", "Outer")
        for name in (f"BF-S/{ring}{i}" for i in range(1, 5))
    )
    assert np.allclose(whole, parts, rtol=1e-5, atol=1e-8)
    # Every quadrant of a ring reads the same on average: the lattice is not
    # centred on the probe, but the ring is centred on the optic axis.
    means = [twin.render_ideal(settings, detector=n).mean() for n in _QUADRANTS]
    assert max(means) / min(means) < 1.02
    haadf = twin.render_ideal(settings, detector="HAADF")
    assert np.allclose(haadf, twin.render_ideal(settings, detector="HAADF/Single"), rtol=1e-6)


def test_a_whole_detector_is_bit_equal_to_the_sum_at_the_stack(twin: TwinMicroscope) -> None:
    """Exactly equal — not close — one step before the interpolation.

    This is the claim DESIGN §3.15 rests on: the whole detector's signal IS the sum of its
    segment rows, the same float32 numbers added, and not a second
    integration through a differently built mask. The two part company only
    at ``render``, where sum-then-interpolate is not interpolate-then-sum in
    float32 — which is why the test above allows a tolerance and this one
    does not.
    """
    renderer = twin._wave
    assert renderer is not None
    stack = renderer.supercell_signals(Aberrations(), (0.0, 0.0), 0.140)
    for detector in ("HAADF", "BF-S", "DF-S"):
        rows = [i for i, n in enumerate(renderer.signal_names) if n.startswith(f"{detector}/")]
        whole = renderer.supercell_image(Aberrations(), (0.0, 0.0), detector, 0.140)
        assert np.array_equal(whole, stack[rows].sum(axis=0)), detector


def test_one_supercell_scan_answers_for_every_signal(twin: TwinMicroscope) -> None:
    """The cache key is the optical state; the detector is not in it any more."""
    # Reaching for the renderer is the point: the cache IS what this asserts.
    renderer = twin._wave
    assert renderer is not None
    renderer.clear()
    assert renderer.cached_states == 0
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    every = twin.list_stem_detectors() + twin.list_stem_segments()
    assert len(every) == 20
    twin.acquire_stem_frames(settings, every)
    assert renderer.cached_states == 1  # twenty signals, one scan
    twin.set_defocus(5e-9)
    try:
        twin.acquire_stem_frames(settings, ["BF-S/Outer1"])
        assert renderer.cached_states == 2  # a new optical state is a new scan
    finally:
        twin.set_defocus(0.0)
    assert renderer.signal_names[0] == "HAADF/Single"
    assert len(renderer.signal_names) == 17


def test_a_segment_frame_carries_its_ring_its_sector_and_its_angles(
    twin: TwinMicroscope,
) -> None:
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    (frame,) = twin.acquire_stem_frames(settings, ["DF-S/Outer3"])
    md = frame.metadata
    assert md.detector == "DF-S/Outer3"
    assert md.camera_length_m == pytest.approx(0.140)
    assert md.collection_angles_rad == pytest.approx((18e-3, 51.71e-3))
    assert md.extra["segment"] == {
        "detector": "DF-S",
        # The two keys every backend's segment dict carries (ABC
        # acquire_stem_frames); the rest is the twin's own geometry.
        "segment": "Outer3",
        "ring": "Outer",
        "index": 3,
        "azimuth_range_rad": [pytest.approx(np.pi), pytest.approx(1.5 * np.pi)],
        # A noise-free twin adds no floor, and says so (analysis/dpc.py reads it).
        "readout_floor_counts": 0.0,
    }
    assert "segments_summed" not in md.extra


def test_a_whole_detector_frame_records_what_it_summed(twin: TwinMicroscope) -> None:
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    (frame,) = twin.acquire_stem_frames(settings, ["BF-S"])
    md = frame.metadata
    assert md.detector == "BF-S"
    assert md.collection_angles_rad == pytest.approx((0.0, 9.81e-3))
    # Whether the COLUMN agrees that the whole detector is the sum of its
    # segments is for a measurement to say; the twin defines it so and says
    # so on every frame it draws.
    assert md.extra["segments_summed"] == list(_QUADRANTS) + [f"BF-S/Outer{i}" for i in range(1, 5)]
    assert "segment" not in md.extra


def test_the_camera_length_moves_a_segment_with_its_ring(twin: TwinMicroscope) -> None:
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    twin.set_camera_length(0.270)
    try:
        (frame,) = twin.acquire_stem_frames(settings, ["BF-S/Outer1"])
        assert frame.metadata.collection_angles_rad == pytest.approx(
            (5e-3 * 140 / 270, 9.81e-3 * 140 / 270)
        )
    finally:
        twin.set_camera_length(0.140)


def test_the_analytic_twin_refuses_a_segment_by_name_and_says_why() -> None:
    analytic = TwinMicroscope(TwinBackendConfig(seed=3))
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    with pytest.raises(NotSupportedError, match="wave physics"):
        analytic.acquire_stem_frames(settings, ["BF-S/Inner1"])
    with pytest.raises(NotSupportedError, match="unknown STEM detector"):
        analytic.acquire_stem_frames(settings, ["NOPE"])
    # The three whole detectors still work, untouched.
    assert len(analytic.acquire_stem_frames(settings, ["HAADF", "BF-S", "DF-S"])) == 3


def test_the_analytic_twin_refuses_a_segment_it_is_merely_asked_to_render() -> None:
    """The bare render refuses too, or a quadrant would come back as the whole field.

    ``render_ideal`` is how a DPC helper reads its four quadrants. The
    analytic renderer draws ONE field and ignores the detector, so an
    unrefused segment name there returns four byte-identical frames and a
    differential signal of exactly zero — a wrong answer that looks like a
    measurement. It is refused with the sentence that names the fix.
    """
    analytic = TwinMicroscope(TwinBackendConfig(seed=3))
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    plain = analytic.render_ideal(settings)
    assert np.array_equal(plain, analytic.render_ideal(settings, detector="HAADF"))
    with pytest.raises(NotSupportedError, match="wave physics"):
        analytic.render_ideal(settings, detector="BF-S/Inner1")
    with pytest.raises(NotSupportedError, match="unknown STEM detector"):
        analytic.render_ideal(settings, detector="NOPE")


def test_a_live_view_runs_on_a_segment(twin: TwinMicroscope) -> None:
    import time

    seen: list[str] = []
    twin.set_live_sink(lambda _data, meta: seen.append(str(meta.get("detector"))))
    try:
        twin.start_live_view(ScanSettings(size_px=16, dwell_time_s=1e-6), "BF-S/Inner2")
        waited = 0.0
        while not seen and waited < 5.0:
            time.sleep(0.02)
            waited += 0.02
        twin.stop_live_view()
    finally:
        twin.set_live_sink(None)
    assert seen and seen[0] == "BF-S/Inner2"


def test_the_row_a_deflected_beam_lands_in_is_the_row_its_azimuth_names(
    twin: TwinMicroscope,
) -> None:
    """A probe beside a column is pulled toward it, and the segment there reads more.

    Nothing else in this file pins a stack ROW to an AZIMUTH: every quadrant
    of a ring reads the same on a centred probe, so a permutation of the four
    rows would pass every other test here. A column is an attractive
    potential, so a probe standing off one deflects toward it and the
    bright-field disc shifts the same way — the classical DPC signal, and the
    reason a segmented detector exists at all.

    Read on DF-S/Outer, the ring the disc edge spills into. BF-S lies wholly
    inside the 30 mrad disc, so a shift barely moves signal between its
    quadrants: BF-S/Inner reads 2-4 % here. The column's DPC is on DF-S for the
    same reason, and DF-S/Outer holds the disc edge wherever the unmeasured
    inner/outer split turns out to lie below 30 mrad.

    Read off the supercell stack rather than a frame, because a frame is the
    whole periodic cell and averages the two sides of a column away. Along
    ``y`` through a Mo column the projected potential is mirror-symmetric, so
    the deflection is purely axial and the two segments on that side lead
    together — which is the sharpest statement of row → azimuth available.
    """
    renderer = twin._wave
    assert renderer is not None
    stack = renderer.supercell_signals(Aberrations(), (0.0, 0.0), 0.140)
    crystal = renderer._sample.crystal
    lx, ly = crystal.cell_a
    _signals, npy, npx = stack.shape
    mo = crystal.positions_a[crystal.numbers == 42][0, :2]
    column = (round(float(mo[1] / ly * npy)) % npy, round(float(mo[0] / lx * npx)) % npx)
    quadrants = [f"DF-S/Outer{index}" for index in range(1, 5)]
    rows = [renderer.signal_names.index(name) for name in quadrants]
    azimuths = [find_segment(twin._config.detectors, name).azimuth_centre_rad for name in quadrants]
    # Two pixels off the column, ~0.7 Å: well inside the Mo's own basin, and
    # a third of the way to the nearest S column.
    for step in (2, -2):
        pixel = ((column[0] + step) % npy, column[1])
        read = np.array([float(stack[row][pixel]) for row in rows])
        # The deflection is toward the column, so the leading pair is the two
        # segments pointing back down the displacement.
        leading = {name for name, value in zip(quadrants, read) if value > read.mean()}
        expected = {
            name for name, azimuth in zip(quadrants, azimuths) if math.sin(azimuth) * step < 0.0
        }
        assert leading == expected, f"step {step}: {dict(zip(quadrants, read))}"
        assert read.max() / read.min() > 1.05  # a real deflection, not round-off
        # Axial: the mirror through the column leaves no x component behind.
        vector = [
            float(sum(value * f(azimuth) for value, azimuth in zip(read, azimuths)))
            for f in (math.cos, math.sin)
        ]
        assert abs(vector[0]) < 0.02 * abs(vector[1])
        assert vector[1] * step < 0.0  # and it points back at the column
