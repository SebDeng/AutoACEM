"""Every noise source against its own arithmetic, and the guard that skips them all."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters import twin_noise
from autoacem.adapters.twin import (
    _DOSE_RATE_COUNTS_PER_S,
    TwinMicroscope,
    carrier_detector_signal,
)
from autoacem.analysis.drift import lattice_periods
from autoacem.config import TwinBackendConfig, TwinClockConfig, TwinNoiseConfig
from autoacem.instrument.types import ScanSettings, StagePosition

_SCAN = ScanSettings(size_px=64, dwell_time_s=1e-6)


def _twin(noise: TwinNoiseConfig | None = None, **updates: object) -> TwinMicroscope:
    values: dict[str, object] = {"seed": 11, "particle_count": 200}
    values.update(updates)
    if noise is not None:
        values["noise"] = noise
    return TwinMicroscope(TwinBackendConfig(**values))  # type: ignore[arg-type]


def test_the_default_noise_config_is_every_source_off() -> None:
    noise = TwinNoiseConfig()
    assert noise.drift_velocity_m_per_s == (0.0, 0.0)
    assert noise.drift_settle_amplitude_m == 0.0
    assert noise.scan_noise_rms_m == 0.0
    assert noise.source_fwhm_m == 0.0
    assert noise.detector_gain == 1.0
    assert noise.detector_offset_counts == 0.0
    assert noise.readout_noise_counts == 0.0
    assert noise.is_off is True
    assert not (noise.moves_the_raster or noise.blurs_the_image or noise.changes_counts)
    assert TwinBackendConfig().noise == noise
    # And each predicate answers for its own sources only.
    assert TwinNoiseConfig(source_fwhm_m=1e-10).blurs_the_image is True
    assert TwinNoiseConfig(source_fwhm_m=1e-10).moves_the_raster is False
    assert TwinNoiseConfig(detector_gain=2.0).changes_counts is True
    assert TwinNoiseConfig(scan_noise_rms_m=1e-12).moves_the_raster is True
    assert TwinNoiseConfig(drift_velocity_m_per_s=(1e-12, 0.0)).moves_the_raster is True


def test_the_stage_is_skipped_entirely_when_every_source_is_at_its_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The analytic path must be bit-for-bit what it was, which means untouched.

    Not "the same numbers by luck": the noise functions are replaced with
    detonators, so a default twin that calls any of them fails here.
    """

    def _detonate(*args: object, **kwargs: object) -> object:
        raise AssertionError("the noise stage ran on a default twin")

    monkeypatch.setattr(twin_noise, "source_blur", _detonate)
    monkeypatch.setattr(twin_noise, "detector_response", _detonate)

    twin = _twin()
    (frame,) = twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert frame.data.dtype == np.uint16 and frame.data.shape == (64, 64)
    # And spelling the default out explicitly renders the same frame.
    explicit = _twin(TwinNoiseConfig())
    implicit = _twin()
    assert np.array_equal(
        explicit.acquire_stem_frames(_SCAN, ["HAADF"])[0].data,
        implicit.acquire_stem_frames(_SCAN, ["HAADF"])[0].data,
    )


def test_source_blur_widens_a_point_to_the_configured_fwhm() -> None:
    image = np.zeros((96, 96))
    image[48, 48] = 1.0
    blurred = twin_noise.source_blur(image, 8.0)
    x = np.arange(96) - 48
    profile = blurred[48]
    sigma = float(np.sqrt((profile * x**2).sum() / profile.sum()))
    # The kernel is truncated at 3 sigma, which costs the second moment ~1 %.
    assert twin_noise.FWHM_PER_SIGMA * sigma == pytest.approx(8.0, rel=0.02)
    assert float(blurred.sum()) == pytest.approx(1.0, rel=1e-9)  # sum preserving
    off = twin_noise.source_blur(image, 0.0)
    assert np.array_equal(off, image)  # off is the identity
    assert off is not image  # and still an array the caller owns
    flat = np.full((32, 32), 7.0)
    assert np.allclose(twin_noise.source_blur(flat, 4.0), 7.0)  # a constant survives


@pytest.mark.parametrize("shape", [(8, 256), (13, 128), (6, 128), (256, 8)])
def test_source_blur_keeps_the_dose_of_a_frame_narrower_than_its_kernel(
    shape: tuple[int, int],
) -> None:
    """A band is a frame too, and a blur wider than the band must not eat it.

    A ScanRegion crops a few rows out of a raster; the kernel is laid into a
    canvas of exactly that shape and wrapped around it, so a kernel taller
    than the band cannot be laid in whole. Clamping it to the short side is
    what keeps the dose — clamping to the LONG side kept a corner of the
    weights and destroyed up to 99 % of the sum.
    """
    flat = np.full(shape, 7.0)
    # 8 px of FWHM is wider than the short side of every shape here.
    blurred = twin_noise.source_blur(flat, 8.0)
    assert blurred.shape == shape
    assert float(blurred.sum()) == pytest.approx(float(flat.sum()), rel=1e-12)
    assert float(np.abs(blurred - 7.0).max()) < 1e-12  # and still flat
    # A point keeps its dose too, wherever the wrap puts it.
    point = np.zeros(shape)
    point[shape[0] // 2, shape[1] // 2] = 1.0
    assert float(twin_noise.source_blur(point, 8.0).sum()) == pytest.approx(1.0, rel=1e-12)


def test_detector_response_is_gain_offset_and_readout_on_a_constant_frame() -> None:
    counts = np.full((256, 256), 100.0)
    plain = twin_noise.detector_response(counts, gain=2.5, offset_counts=30.0)
    assert np.allclose(plain, 280.0)
    rng = np.random.default_rng(4)
    noisy = twin_noise.detector_response(
        counts, gain=1.0, offset_counts=0.0, readout_sigma=5.0, rng=rng
    )
    assert float(noisy.mean()) == pytest.approx(100.0, abs=0.2)
    assert float(noisy.std()) == pytest.approx(5.0, rel=0.05)
    assert np.array_equal(twin_noise.detector_response(counts), counts)  # defaults are identity
    with pytest.raises(ValueError, match="random generator"):
        twin_noise.detector_response(counts, readout_sigma=5.0)


def test_the_twin_applies_the_detector_response_to_what_it_acquires() -> None:
    """A blanked frame is a constant expectation, so gain and offset are readable."""
    plain = _twin()
    responsive = _twin(TwinNoiseConfig(detector_gain=10.0, detector_offset_counts=100.0))
    for twin in (plain, responsive):
        twin.blank_beam()
    (a,) = plain.acquire_stem_frames(_SCAN, ["HAADF"])
    (b,) = responsive.acquire_stem_frames(_SCAN, ["HAADF"])
    assert float(a.data.mean()) == pytest.approx(1.0, abs=0.2)
    assert float(b.data.mean()) == pytest.approx(110.0, abs=1.0)


def test_source_size_blurs_the_frame_the_twin_acquires() -> None:
    sharp = _twin(seed=11)
    fuzzy = _twin(TwinNoiseConfig(source_fwhm_m=1.2e-7), seed=11)
    for twin in (sharp, fuzzy):
        twin.set_field_of_view(2e-6)
        twin.set_defocus(0.0)
    (a,) = sharp.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=20e-6), ["HAADF"])
    (b,) = fuzzy.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=20e-6), ["HAADF"])
    # 120 nm of source at a 31 nm pixel is ~4 px of blur: the picture keeps its
    # dose and loses its edges. The dwell is the one that keeps the brightest
    # pixel under the uint16 ceiling — a saturating frame would lose dose to
    # the clip instead, and lose it only where it is sharp.
    assert float(b.data.mean()) == pytest.approx(float(a.data.mean()), rel=0.02)

    def edges(data: np.ndarray) -> float:
        return float(np.abs(np.diff(data.astype(np.float64), axis=1)).mean())

    assert edges(b.data) < 0.7 * edges(a.data)


def test_the_same_seed_reproduces_a_noisy_frame_exactly() -> None:
    noise = TwinNoiseConfig(
        source_fwhm_m=6e-8,
        detector_gain=1.5,
        detector_offset_counts=20.0,
        readout_noise_counts=4.0,
    )
    first = _twin(noise, seed=23)
    second = _twin(noise, seed=23)
    (a,) = first.acquire_stem_frames(_SCAN, ["HAADF"])
    (b,) = second.acquire_stem_frames(_SCAN, ["HAADF"])
    assert np.array_equal(a.data, b.data)
    third = _twin(noise, seed=24)
    (c,) = third.acquire_stem_frames(_SCAN, ["HAADF"])
    assert not np.array_equal(a.data, c.data)


_ATOMIC = ScanSettings(size_px=64, dwell_time_s=20e-6)


def _row_shift(row: np.ndarray, reference: np.ndarray, span: int = 4) -> int:
    """Whole-pixel shift of ``row`` relative to ``reference``, by cross-correlation.

    The lattice period is ~10 px at the field these tests use, so a search
    span of 4 cannot alias one fringe onto the next.
    """
    a = row.astype(np.float64) - float(row.mean())
    b = reference.astype(np.float64) - float(reference.mean())
    scores = [float(np.dot(np.roll(b, k), a)) for k in range(-span, span + 1)]
    return int(np.argmax(scores)) - span


def _lattice_twin(noise: TwinNoiseConfig, **updates: object) -> TwinMicroscope:
    """The analytic MoS2 world at 2 nm: strong fringes in every row to correlate."""
    # The settle's rings are timed by the clock block here; the column's action times (model
    # action_time, DESIGN §3.43) are pinned off, so a move costs what each test sets.
    values: dict[str, object] = {
        "seed": 11, "sample": "mos2", "vacancy_fraction": 0.0, "models": {"action_time": False},
    }  # fmt: skip
    values.update(updates)
    twin = TwinMicroscope(TwinBackendConfig(noise=noise, **values))  # type: ignore[arg-type]
    twin.set_field_of_view(2e-9)
    twin.set_defocus(0.0)
    return twin


def test_row_offsets_are_the_drift_arithmetic() -> None:
    config = TwinNoiseConfig(drift_velocity_m_per_s=(2e-9, -1e-9))
    offsets = twin_noise.row_offsets_m(config, rows=4, row_time_s=0.5, t_start_s=1.0)
    assert offsets.shape == (4, 2)
    assert offsets[:, 0] == pytest.approx([2e-9, 3e-9, 4e-9, 5e-9])  # v * t, absolute time
    assert offsets[:, 1] == pytest.approx([-1e-9, -1.5e-9, -2e-9, -2.5e-9])
    # No drift, no offsets, and no generator needed.
    assert np.array_equal(
        twin_noise.row_offsets_m(TwinNoiseConfig(), rows=3, row_time_s=1.0, t_start_s=5.0),
        np.zeros((3, 2)),
    )


def test_the_settle_term_decays_along_the_move_with_its_time_constant() -> None:
    config = TwinNoiseConfig(drift_settle_amplitude_m=8e-9, drift_settle_time_s=0.25)
    offsets = twin_noise.row_offsets_m(
        config,
        rows=3,
        row_time_s=0.25,
        t_start_s=0.0,
        last_stage_move=(0.0, 0.6, -0.8),  # a unit direction, 3-4-5
    )
    decay = np.exp(-np.arange(3.0))
    assert offsets[:, 0] == pytest.approx(8e-9 * 0.6 * decay)
    assert offsets[:, 1] == pytest.approx(8e-9 * -0.8 * decay)
    # Never a move, never a settle.
    without = twin_noise.row_offsets_m(config, rows=3, row_time_s=0.25, t_start_s=0.0)
    assert np.array_equal(without, np.zeros((3, 2)))


def test_scan_noise_has_the_configured_rms_and_only_along_the_fast_axis() -> None:
    config = TwinNoiseConfig(scan_noise_rms_m=2e-11)
    rng = np.random.default_rng(0)
    offsets = twin_noise.row_offsets_m(config, rows=4096, row_time_s=1e-3, t_start_s=0.0, rng=rng)
    rms = float(np.sqrt((offsets[:, 0] ** 2).mean()))
    # 4096 rows, not 256: 256 samples carry an 8.8 % standard error on an RMS,
    # which is the same size as the 10 % to check.
    assert rms == pytest.approx(2e-11, rel=0.02)
    assert np.array_equal(offsets[:, 1], np.zeros(4096))  # a scan line jitters laterally
    with pytest.raises(ValueError, match="random generator"):
        twin_noise.row_offsets_m(config, rows=4, row_time_s=1e-3, t_start_s=0.0)


def test_resample_rows_reads_each_row_at_its_own_offset() -> None:
    padded = np.arange(12 * 12, dtype=np.float64).reshape(12, 12)
    pad = 2
    zero = twin_noise.resample_rows(padded, np.zeros((8, 2)), pad)
    assert np.array_equal(zero, padded[2:10, 2:10])  # no offset, no interpolation

    # A sample displaced by +2 px in x shows, at every scan coordinate, what
    # was 2 px back: the picture moves +2.
    shifted = twin_noise.resample_rows(padded, np.tile([2.0, 0.0], (8, 1)), pad)
    assert np.array_equal(shifted, padded[2:10, 0:8])
    down = twin_noise.resample_rows(padded, np.tile([0.0, 1.0], (8, 1)), pad)
    assert np.array_equal(down, padded[1:9, 2:10])

    # A ramp shears: row r moves by r/4 px, and the halves interpolate.
    ramp = np.zeros((8, 2))
    ramp[:, 0] = np.arange(8) / 4.0
    sheared = twin_noise.resample_rows(padded, ramp, pad)
    assert sheared[0, 3] == pytest.approx(padded[2, 5])
    assert sheared[2, 3] == pytest.approx(0.5 * (padded[4, 4] + padded[4, 5]))
    assert sheared[4, 3] == pytest.approx(padded[6, 4])


def test_a_constant_drift_shears_the_raster_by_the_arithmetic() -> None:
    """vx * row_time / pixel_size pixels per row, measured against the clean frame."""
    px = 2e-9 / 64
    row_time = 64 * 20e-6
    vx = 3.0 * px / (63 * row_time)  # exactly 3 px of shear over 63 rows
    twin = _lattice_twin(TwinNoiseConfig(drift_velocity_m_per_s=(vx, 0.0)))
    (frame,) = twin.acquire_stem_frames(_ATOMIC, ["HAADF"])  # the first scan starts at t = 0
    clean = twin.render_ideal(_ATOMIC)  # render_ideal is the state, without the drift
    assert [_row_shift(frame.data[r], clean[r]) for r in (0, 21, 42, 63)] == [0, 1, 2, 3]


def test_the_settle_after_a_stage_move_fades_from_the_frame() -> None:
    px = 2e-9 / 64
    twin = _lattice_twin(
        TwinNoiseConfig(drift_settle_amplitude_m=3.0 * px, drift_settle_time_s=0.5),
        clock=TwinClockConfig(acquire_overhead_s=2.5),
    )
    twin.move_stage(StagePosition(x=1e-9))  # +x, at twin time 0
    clean = twin.render_ideal(_ATOMIC)
    (right_after,) = twin.acquire_stem_frames(_ATOMIC, ["HAADF"])
    (five_taus_later,) = twin.acquire_stem_frames(_ATOMIC, ["HAADF"])
    assert _row_shift(right_after.data[0], clean[0]) == 3
    assert _row_shift(five_taus_later.data[0], clean[0]) == 0
    # A move that travels no distance leaves no direction to ring along.
    assert twin._last_stage_move is not None
    twin.move_stage(StagePosition(z=1e-9))
    assert twin._last_stage_move[0] == 0.0  # unchanged: z is not a lateral move


def test_scan_noise_jitters_the_rows_of_an_acquired_frame() -> None:
    px = 2e-9 / 64
    twin = _lattice_twin(TwinNoiseConfig(scan_noise_rms_m=1.5 * px), seed=3)
    (frame,) = twin.acquire_stem_frames(_ATOMIC, ["HAADF"])
    clean = twin.render_ideal(_ATOMIC)
    shifts = np.array([_row_shift(frame.data[r], clean[r]) for r in range(64)])
    assert float(np.sqrt((shifts**2).mean())) == pytest.approx(1.5, rel=0.35)
    assert int(np.abs(np.diff(shifts)).sum()) > 16  # row to row, not a slow ramp

    same = _lattice_twin(TwinNoiseConfig(scan_noise_rms_m=1.5 * px), seed=3)
    assert np.array_equal(same.acquire_stem_frames(_ATOMIC, ["HAADF"])[0].data, frame.data)


def test_the_default_twin_still_never_calls_the_noise_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _detonate(*args: object, **kwargs: object) -> object:
        raise AssertionError("the noise stage ran on a default twin")

    monkeypatch.setattr(twin_noise, "row_offsets_m", _detonate)
    monkeypatch.setattr(twin_noise, "resample_rows", _detonate)
    twin = _twin()
    (frame,) = twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert frame.data.shape == (64, 64)


def test_drift_on_the_wave_path_resamples_and_does_not_re_render() -> None:
    """The supercell image is cached per optical state; padding is a resample.

    A padded canvas that forced a rebuild would turn every drifting frame
    into the 12 s re-render the cache exists to avoid.
    """
    px = 1e-9 / 32
    wave = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=42,
            supercell=(3, 2),
            rotation_rad=0.0,
            vacancy_fraction=0.0,
            ht_v=80e3,
            aperture_rad=30e-3,
            smatrix_interpolation=2,
            noise=TwinNoiseConfig(drift_velocity_m_per_s=(2.0 * px / 0.02, 0.0)),
        )
    )
    wave.set_defocus(0.0)
    wave.set_field_of_view(1e-9)
    settings = ScanSettings(size_px=32, dwell_time_s=20e-6)
    (first,) = wave.acquire_stem_frames(settings, ["HAADF"])
    (second,) = wave.acquire_stem_frames(settings, ["HAADF"])
    assert first.data.shape == (32, 32)
    assert len(wave._wave._stacks) == 1  # one optical state, one cached supercell
    assert not np.array_equal(first.data, second.data)  # the second starts later, and has moved


def test_the_pad_is_the_frames_excursion_not_the_hours_drift() -> None:
    """An hour of accumulated drift rides in the render origin, not in the canvas.

    2e-11 m/s is a quiet room; an hour of it is 72 nm, which at an atomic
    field is 2300 pixels. Padding a canvas by that would grow the render
    with the hour and miss the PSF cache once per frame. Only the row-to-row
    excursion inside one frame needs a pad.
    """
    px = 2e-9 / 64
    drift = TwinNoiseConfig(drift_velocity_m_per_s=(2e-11, -1e-11), scan_noise_rms_m=2e-11)
    twin = _lattice_twin(drift)
    twin._twin_time_s = 3600.0  # an hour into the session
    offsets = (
        twin_noise.row_offsets_m(
            drift, 64, 64 * 20e-6, twin.twin_time_s, rng=np.random.default_rng(0)
        )
        / px
    )
    assert float(np.abs(offsets).max()) > 2000.0  # the displacement really is that big
    base, residual, pads = twin._drift_geometry(offsets)
    assert base is not None and residual is not None
    assert max(pads) <= 4  # and the canvas grows by a shear and a jitter, not by an hour
    (frame,) = twin.acquire_stem_frames(_ATOMIC, ["HAADF"])
    assert frame.data.shape == (64, 64)

    # Constant drift: every frame has the same residual, so the padded canvas
    # is one shape and the PSF kernel it needs is built once and reused.
    steady = _lattice_twin(TwinNoiseConfig(drift_velocity_m_per_s=(2e-11, -1e-11)))
    steady._twin_time_s = 3600.0
    for _ in range(4):
        steady.acquire_stem_frames(_ATOMIC, ["HAADF"])
    assert len(steady._psf_cache) == 1


def test_a_settle_that_never_had_a_move_pads_and_resamples_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every offset zero is the un-drifted render, exactly."""

    def _detonate(*args: object, **kwargs: object) -> object:
        raise AssertionError("a raster that never moved was resampled")

    monkeypatch.setattr(twin_noise, "resample_rows", _detonate)
    px = 2e-9 / 64
    settled = _lattice_twin(
        TwinNoiseConfig(drift_settle_amplitude_m=3.0 * px, drift_settle_time_s=0.5)
    )
    (frame,) = settled.acquire_stem_frames(_ATOMIC, ["HAADF"])  # no stage move, no ring
    plain = _lattice_twin(TwinNoiseConfig())
    assert np.array_equal(plain.acquire_stem_frames(_ATOMIC, ["HAADF"])[0].data, frame.data)


def test_the_source_blur_acts_on_what_the_detector_integrated() -> None:
    """The blur is of the image the detector read.

    The carrier world's HAADF response is nonlinear — ``I*exp(-I/F)``, which
    turns over — so blurring the field and then converting it is a different
    picture from converting and then blurring, by half the peak here. Only
    the second is the finite source. The frame is reproduced exactly: the
    twin's next draw from its own generator is this scan's Poisson.
    """
    fwhm_m = 4e-7
    fov = 6e-6
    settings = ScanSettings(size_px=64, dwell_time_s=2e-6)
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=5,
            sample="half_grid",
            lamella_count=0,
            carrier_response="measured",
            noise=TwinNoiseConfig(source_fwhm_m=fwhm_m),
            # The frame is rebuilt below from the shared stream's state: keyed_noise off.
            models={"keyed_noise": False},
        )
    )
    twin.set_field_of_view(fov)
    twin.set_defocus(0.0)
    field = twin.render_ideal(settings)
    stream = twin._rng.bit_generator.state
    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])

    def counts(expected: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng()
        rng.bit_generator.state = stream
        return np.clip(rng.poisson(expected), 0, np.iinfo(np.uint16).max).astype(np.uint16)

    def convert(image: np.ndarray) -> np.ndarray:
        signal = np.clip(carrier_detector_signal(image, "HAADF"), 0.0, None)
        return signal * settings.dwell_time_s * _DOSE_RATE_COUNTS_PER_S

    def blur(image: np.ndarray) -> np.ndarray:
        return twin_noise.source_blur(image, fwhm_m / (fov / settings.size_px))

    assert np.array_equal(frame.data, counts(blur(convert(field))))
    assert not np.array_equal(frame.data, counts(convert(blur(field))))


def test_the_ring_starts_when_the_stage_arrives_not_when_it_was_told() -> None:
    """A settle is what the mechanics do after the motion, so it starts after it."""
    px = 2e-9 / 64
    twin = _lattice_twin(
        TwinNoiseConfig(drift_settle_amplitude_m=3.0 * px, drift_settle_time_s=0.5),
        clock=TwinClockConfig(stage_settle_s=1.0),
    )
    twin.move_stage(StagePosition(x=1e-9))
    assert twin.twin_time_s == 1.0
    assert twin._last_stage_move == (1.0, 1.0, 0.0)  # arrival, not the command
    clean = twin.render_ideal(_ATOMIC)
    (right_after,) = twin.acquire_stem_frames(_ATOMIC, ["HAADF"])
    # Two settle times of decay would have left 0.4 px of this, and no shift.
    assert _row_shift(right_after.data[0], clean[0]) == 3


def test_a_lateral_restore_rings_the_settle_without_moving_the_clock() -> None:
    """Restore drives the stage like any other move; it just does not spend time."""
    px = 2e-9 / 64
    twin = _lattice_twin(
        TwinNoiseConfig(drift_settle_amplitude_m=3.0 * px, drift_settle_time_s=0.5)
    )
    parked = twin.snapshot()  # the stage at x = 0
    twin.move_stage(StagePosition(x=1e-9))
    twin.acquire_stem_frames(_ATOMIC, ["HAADF"])  # some instrument time passes
    at = twin.twin_time_s
    twin.restore(parked)
    assert twin.twin_time_s == at  # the clock is recorded, never restored
    assert twin._last_stage_move == (at, -1.0, 0.0)  # and the ring runs the other way
    clean = twin.render_ideal(_ATOMIC)
    (right_after,) = twin.acquire_stem_frames(_ATOMIC, ["HAADF"])
    assert _row_shift(right_after.data[0], clean[0]) == -3
    # A restore that finds the stage where it wants it leaves the ring alone.
    ring = twin._last_stage_move
    twin.restore(twin.snapshot())
    assert twin._last_stage_move == ring


def test_the_crater_blur_conserves_dose_at_the_pixel_where_the_clamp_moved() -> None:
    """The blur's kernel clamp, pinned (DESIGN §3.14).

    ``twin._gaussian_blur`` delegates to ``twin_noise.source_blur``, whose
    kernel clamp is ``(min(rows, cols) - 1) // 2`` and not
    ``max(rows, cols) // 2``. At a 2 nm / 64 px field the crater's sigma is 16 px, so 3 sigma is 48
    and the two clamps differ: 31 (a 63x63 kernel, which fits) against 32 (a
    65x65 kernel laid into a 64x64 canvas, whose overhang is thrown away). The
    first is the correct answer — the dose the model deposits is the dose the
    sample loses — and this is what it looks like, so a later change to the
    blur has to argue with a number.

    Coarser fields are untouched: at 4 nm / 64 px and 10 nm / 128 px the two
    clamps agree exactly.
    """
    from autoacem.instrument.types import BeamShift

    twin = TwinMicroscope(TwinBackendConfig())
    twin.set_defocus(0.0)  # the twin starts off-focus; a crater needs a sharp view
    twin.set_field_of_view(2e-9)
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    before = twin.render_ideal(settings)
    twin.park_beam(BeamShift(), dwell_s=2.0)
    twin.unpark_beam()
    assert not np.array_equal(twin.render_ideal(settings), before)

    # The sampling coordinates of that same field, at zero tilt.
    px = 2e-9 / 64
    axis = -1e-9 + (np.arange(64) + 0.5) * px
    removal = twin._removal(axis, axis)
    assert float(removal.min()) == pytest.approx(0.0, abs=1e-6)
    assert float(removal.max()) == pytest.approx(1.0, abs=1e-6)
    # 0.9591 with the kernel that fits; 0.9869 with the one that was truncated.
    assert float(removal.mean()) == pytest.approx(0.959112996040, abs=1e-6)

    # And the claim underneath the pin: at this sigma the blur loses no dose.
    seconds = np.zeros((64, 64))
    seconds[32, 32] = 2.0
    sigma_px = 5e-10 / px
    blurred = twin_noise.source_blur(seconds, sigma_px * twin_noise.FWHM_PER_SIGMA)
    assert float(blurred.sum()) == pytest.approx(2.0, rel=1e-12)


def _analytic_mos2(**noise: object) -> TwinMicroscope:
    """The analytic MoS2 lattice, at an atomic field. No S-matrix, milliseconds."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=3,
            sample="mos2",
            vacancy_fraction=0.01,
            clock=TwinClockConfig(acquire_overhead_s=0.0),
            noise=TwinNoiseConfig(**noise),  # type: ignore[arg-type]
            time_scale=0.0,
        )
    )
    twin.set_defocus(0.0)
    twin.set_field_of_view(5e-9)
    return twin


def test_the_two_new_raster_knobs_are_off_by_default() -> None:
    """A default TwinNoiseConfig must not enter one line of the code below."""
    noise = TwinNoiseConfig()
    assert noise.scan_distortion is None
    assert noise.flyback_s == 0.0
    assert not noise.distorts_the_raster
    assert not noise.delays_the_line
    assert noise.is_off
    # And an identity declared explicitly is still not a distortion: entering
    # the resample for it would cost a bilinear read of every frame to
    # reproduce the frame exactly.
    assert not TwinNoiseConfig(scan_distortion=((1.0, 0.0), (0.0, 1.0))).distorts_the_raster
    assert TwinNoiseConfig(scan_distortion=((1.01, 0.0), (0.0, 1.0))).distorts_the_raster
    assert TwinNoiseConfig(flyback_s=1e-3).delays_the_line
    assert not TwinNoiseConfig(flyback_s=1e-3).is_off


def test_a_declared_identity_distortion_is_the_undistorted_frame_to_the_last_bit() -> None:
    """The predicate is the guard, and this is what it guards."""
    plain = _analytic_mos2()
    identity = _analytic_mos2(scan_distortion=((1.0, 0.0), (0.0, 1.0)))
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    (a,) = plain.acquire_stem_frames(settings, ["HAADF"])
    (b,) = identity.acquire_stem_frames(settings, ["HAADF"])
    assert np.array_equal(a.data, b.data)
    plain.close()
    identity.close()


def test_a_scan_distortion_strains_the_lattice_by_exactly_its_own_matrix() -> None:
    """The physics, against the tree's own `lattice_periods` and nothing else.

    A specimen translation `a` appears in the image at `M^-1 a`, so mapping
    every translation the distorted frame reports back through `M` has to
    give a real lattice translation — the same length as the undistorted
    frame's. Measured on this fixture: the two distorted translations map
    back to 316.12 pm and 316.10 pm against the undistorted 315.85 pm, i.e.
    0.088 % and 0.080 % out; the bound below is 0.5 %, 5.7x the worse of
    them. Which of the six hexagonal directions comes back shortest DOES
    change under the distortion — 315.85 pm becomes 300.26 pm — which is
    why the assertion is on the mapped-back length rather than on a vector.
    """
    matrix = np.array([[1.05, 0.02], [0.02, 1.0]])
    plain = _analytic_mos2()
    skewed = _analytic_mos2(scan_distortion=((1.05, 0.02), (0.02, 1.0)))
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    (a,) = plain.acquire_stem_frames(settings, ["HAADF"])
    (b,) = skewed.acquire_stem_frames(settings, ["HAADF"])
    pixel = a.metadata.pixel_size_m

    undistorted = lattice_periods(a.data.astype(np.float64), pixel)
    distorted = lattice_periods(b.data.astype(np.float64), pixel)
    assert undistorted and distorted
    truth = min(float(np.hypot(*t)) for t in undistorted)
    # The distortion is visible at all. A LOWER bound, so it sits below the
    # measurement: the shortest translation moves 15.58 pm (315.85 -> 300.26),
    # and the bar is 10 pm.
    assert abs(min(float(np.hypot(*t)) for t in distorted) - truth) > 10e-12
    for translation in distorted:
        mapped = matrix @ np.asarray(translation)
        assert abs(float(np.hypot(*mapped)) - truth) < 0.005 * truth

    plain.close()
    skewed.close()


def test_a_flyback_costs_instrument_time_and_no_dose() -> None:
    """`T_line = columns * dwell + flyback`, and the ledger does not charge it."""
    settings = ScanSettings(size_px=128, dwell_time_s=1e-5)
    plain = TwinMicroscope(
        TwinBackendConfig(
            seed=7,
            sample="au_holey",
            clock=TwinClockConfig(acquire_overhead_s=0.4),
            noise=TwinNoiseConfig(),
            dose_from_imaging=True,
            time_scale=0.0,
            # The flyback's time would move the cold FEG's current (DESIGN §3.46): pinned off.
            models={"cold_feg": False},
        )
    )
    delayed = TwinMicroscope(
        TwinBackendConfig(
            seed=7,
            sample="au_holey",
            clock=TwinClockConfig(acquire_overhead_s=0.4),
            noise=TwinNoiseConfig(flyback_s=1e-3),
            dose_from_imaging=True,
            time_scale=0.0,
            # The flyback's time would move the cold FEG's current (DESIGN §3.46): pinned off.
            models={"cold_feg": False},
        )
    )
    for twin in (plain, delayed):
        twin.set_field_of_view(1e-7)
    before_plain, before_delayed = plain.twin_time_s, delayed.twin_time_s
    (a,) = plain.acquire_stem_frames(settings, ["HAADF"])
    (b,) = delayed.acquire_stem_frames(settings, ["HAADF"])

    # 128 * 128 * 10 us = 0.16384 s, + 0.4 s overhead = 0.56384 s, plus 128
    # lines of 1 ms flyback. Exact arithmetic, so the tolerance is float noise
    # (1e-9 s) rather than a margin: the twin's clock is a sum of doubles.
    assert plain.twin_time_s - before_plain == pytest.approx(0.56384, abs=1e-9)
    assert delayed.twin_time_s - before_delayed == pytest.approx(0.56384 + 0.128, abs=1e-9)
    # Same electrons on the same rectangle: the flyback is dead time, not dose.
    # ``dose_from_imaging`` is on precisely so there IS a rectangle to compare:
    # the twin's default is off, and an empty ledger would assert nothing.
    assert plain._dose_rects[-1] == delayed._dose_rects[-1]
    # And with nothing drifting, a flyback changes no picture at all.
    assert np.array_equal(a.data, b.data)
    plain.close()
    delayed.close()


def test_a_flyback_lengthens_the_row_the_drift_is_sampled_over() -> None:
    """The one place the flyback reaches the picture: the drift's own row period."""
    settings = ScanSettings(size_px=128, dwell_time_s=1e-5)
    drift = {"drift_velocity_m_per_s": (5e-10, 0.0)}
    plain = _analytic_mos2(**drift)
    delayed = _analytic_mos2(flyback_s=1e-3, **drift)
    (a,) = plain.acquire_stem_frames(settings, ["HAADF"])
    (b,) = delayed.acquire_stem_frames(settings, ["HAADF"])
    # row_time 1.28 ms against 2.28 ms: the same drift shears the frame 1.78x
    # further, so the frames cannot be the same picture.
    assert not np.array_equal(a.data, b.data)
    plain.close()
    delayed.close()
