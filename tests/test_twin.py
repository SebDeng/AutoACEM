"""Digital-twin adapter tests: Microscope contract behavior, determinism, imaging physics."""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import SiteConfig, TwinBackendConfig, create_microscope
from autoacem.errors import (
    AdapterError,
    NotSupportedError,
    SafetyError,
    SurveySafetyViolation,
)
from autoacem.events import Event, EventBus
from autoacem.instrument.types import (
    BeamShift,
    InstrumentInfo,
    OpticalMode,
    ScanRegion,
    ScanSettings,
    StagePosition,
    TimingOverheads,
)
from autoacem.survey_contract import SurveyContract


def _twin(
    seed: int = 11, particle_count: int = 500, events: EventBus | None = None
) -> TwinMicroscope:
    return TwinMicroscope(TwinBackendConfig(seed=seed, particle_count=particle_count), events=events)


def _nv(img: np.ndarray) -> float:
    """Normalized variance (var / mean^2); requires signal in the window."""
    mean = float(img.mean())
    assert mean > 0, "no signal in rendered window"
    return float(img.var()) / mean**2


def test_initial_state() -> None:
    twin = _twin()
    assert twin.get_optical_mode() is OpticalMode.STEM
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    assert twin.get_defocus() == pytest.approx(1e-6)
    stage = twin.get_stage()
    for axis in ("x", "y", "z", "alpha", "beta"):
        assert getattr(stage, axis) == pytest.approx(0.0, abs=1e-15)
    assert twin.is_beam_blanked() is False
    assert twin.list_stem_detectors() == ["HAADF", "BF-S", "DF-S"]
    assert isinstance(twin.describe(), InstrumentInfo)


def test_render_ideal_is_deterministic_across_instances() -> None:
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    a = _twin(seed=3)
    b = _twin(seed=3)
    img_a = a.render_ideal(settings)
    img_b = b.render_ideal(settings)
    assert img_a.dtype == np.float64
    assert img_a.shape == (128, 128)
    assert np.array_equal(img_a, img_b)
    assert np.array_equal(img_a, a.render_ideal(settings))


def test_render_ideal_differs_across_seeds() -> None:
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    a = _twin(seed=3)
    a.set_field_of_view(1e-5)
    b = _twin(seed=4)
    b.set_field_of_view(1e-5)
    assert not np.array_equal(a.render_ideal(settings), b.render_ideal(settings))


def test_acquire_frame_shape_dtype_metadata() -> None:
    twin = _twin()
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    frames = twin.acquire_stem_frames(settings, ["HAADF"])
    assert len(frames) == 1
    frame = frames[0]
    assert frame.data.shape == (64, 64)
    assert frame.data.dtype == np.uint16
    md = frame.metadata
    assert md.detector == "HAADF"
    assert md.optical_mode is OpticalMode.STEM
    assert md.field_of_view_m == pytest.approx(2e-6)
    assert md.pixel_size_m == pytest.approx(2e-6 / 64)
    assert md.defocus_m == pytest.approx(1e-6)
    assert md.dwell_time_s == pytest.approx(1e-6)
    assert md.is_beam_blanked is False
    assert md.stage.x == pytest.approx(0.0, abs=1e-15)
    assert isinstance(md.acquired_at, datetime)


def test_bf_is_inverted_contrast_and_detector_order_preserved() -> None:
    twin = _twin(particle_count=40)  # sparse: view is mostly background
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    haadf, bf = twin.acquire_stem_frames(settings, ["HAADF", "BF-S"])
    assert haadf.metadata.detector == "HAADF"
    assert bf.metadata.detector == "BF-S"
    assert float(bf.data.mean()) > float(haadf.data.mean())


def test_defocus_blur_lowers_normalized_variance() -> None:
    twin = _twin()
    twin.set_field_of_view(5e-6)
    settings = ScanSettings(size_px=256, dwell_time_s=1e-6)
    twin.set_defocus(0.0)
    sharp = twin.render_ideal(settings)
    twin.set_defocus(2e-6)
    blurred = twin.render_ideal(settings)
    assert _nv(sharp) > _nv(blurred)


def test_background_texture_fills_empty_regions_deterministically() -> None:
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    a = _twin(seed=5)
    a.move_stage(StagePosition(x=6e-6))  # far from the origin cluster
    img_a = a.render_ideal(settings)
    assert float(img_a.std()) > 1e-3  # amorphous structure, not a blank tile
    b = _twin(seed=5)
    b.move_stage(StagePosition(x=6e-6))
    assert np.array_equal(img_a, b.render_ideal(settings))  # bit-identical per seed


def test_alpha_tilt_changes_projection_and_brightens() -> None:
    twin = _twin()
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    flat = twin.render_ideal(settings)
    twin.move_stage(StagePosition(alpha=0.4))
    tilted = twin.render_ideal(settings)
    assert not np.allclose(flat, tilted)  # y foreshortening changes the view
    assert float(tilted.mean()) > float(flat.mean())  # mass-thickness brightening


def test_beta_tilt_changes_projection_and_brightens() -> None:
    twin = _twin()
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    flat = twin.render_ideal(settings)
    twin.move_stage(StagePosition(beta=0.4))
    tilted = twin.render_ideal(settings)
    assert not np.allclose(flat, tilted)  # x foreshortening changes the view
    assert float(tilted.mean()) > float(flat.mean())  # mass-thickness brightening


def test_stage_move_changes_rendered_window() -> None:
    twin = _twin()
    twin.set_field_of_view(5e-6)
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    at_origin = twin.render_ideal(settings)
    twin.move_stage(StagePosition(x=5e-6, y=-5e-6))
    moved = twin.render_ideal(settings)
    assert float(at_origin.sum()) > 0
    assert not np.array_equal(at_origin, moved)


def test_move_stage_relative_and_partial_axes() -> None:
    twin = _twin()
    twin.move_stage(StagePosition(x=1e-6, y=2e-6))
    twin.move_stage(StagePosition(x=5e-7), relative=True)
    stage = twin.get_stage()
    assert stage.x == pytest.approx(1.5e-6)
    assert stage.y == pytest.approx(2e-6)  # None axes untouched by relative move
    assert stage.z == pytest.approx(0.0, abs=1e-15)


def test_direct_twin_with_contract_refuses_radial_corner_without_moving() -> None:
    contract = SurveyContract.for_testing(radius_m=990e-6)
    twin = TwinMicroscope(
        TwinBackendConfig(stage_travel_m=990e-6), survey_contract=contract
    )

    with pytest.raises(SurveySafetyViolation) as excinfo:
        twin.move_stage(StagePosition(x=800e-6, y=800e-6))

    assert excinfo.value.decision.reason == "survey_envelope"
    assert excinfo.value.decision.target.x == pytest.approx(800e-6)
    assert excinfo.value.decision.target.y == pytest.approx(800e-6)
    assert twin.get_stage().x == pytest.approx(0.0, abs=1e-15)
    assert twin.get_stage().y == pytest.approx(0.0, abs=1e-15)


def test_contract_free_twin_preserves_unrestricted_direct_motion() -> None:
    twin = TwinMicroscope(TwinBackendConfig(stage_travel_m=990e-6))
    twin.move_stage(StagePosition(x=800e-6, y=800e-6))
    assert twin.get_stage().x == pytest.approx(800e-6)
    assert twin.get_stage().y == pytest.approx(800e-6)


def test_create_microscope_threads_site_contract_into_twin() -> None:
    contract = SurveyContract.for_testing(radius_m=990e-6)
    twin = create_microscope(
        SiteConfig(
            name="configured-survey-twin",
            backend=TwinBackendConfig(stage_travel_m=990e-6),
            survey=contract,
        )
    )
    try:
        with pytest.raises(SurveySafetyViolation):
            twin.move_stage(StagePosition(x=800e-6, y=800e-6))
    finally:
        twin.close()


def test_blanked_beam_gives_near_dark_frames() -> None:
    twin = _twin()
    twin.blank_beam()
    assert twin.is_beam_blanked() is True
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
    assert frame.metadata.is_beam_blanked is True
    assert float(frame.data.mean()) < 3.0  # Poisson with ~1 count mean
    twin.unblank_beam()
    assert twin.is_beam_blanked() is False


def test_setters_validate_ranges_and_are_idempotent() -> None:
    twin = _twin()
    twin.set_field_of_view(2e-6)
    twin.set_field_of_view(2e-6)  # idempotent re-set must succeed silently
    twin.set_defocus(1e-6)
    twin.set_defocus(1e-6)
    with pytest.raises(AdapterError):
        twin.set_field_of_view(1e-3)
    with pytest.raises(AdapterError):
        # The floor is one ångström since the wave path images unit cells;
        # below that there is no lattice left to resolve.
        twin.set_field_of_view(1e-11)
    with pytest.raises(AdapterError):
        twin.set_defocus(2e-4)
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    assert twin.get_defocus() == pytest.approx(1e-6)


def test_snapshot_restore_round_trip() -> None:
    twin = _twin()
    snap = twin.snapshot()
    assert snap.optical_mode is OpticalMode.STEM
    twin.set_field_of_view(8e-6)
    twin.set_defocus(-3e-6)
    twin.move_stage(StagePosition(x=2e-6, y=1e-6, z=5e-7))
    twin.blank_beam()
    twin.restore(snap)
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    assert twin.get_defocus() == pytest.approx(1e-6)
    stage = twin.get_stage()
    assert stage.x == pytest.approx(0.0, abs=1e-15)
    assert stage.y == pytest.approx(0.0, abs=1e-15)
    assert stage.z == pytest.approx(0.0, abs=1e-15)
    assert twin.is_beam_blanked() is False


def test_restore_refuses_optical_mode_mismatch() -> None:
    twin = _twin()
    snap = twin.snapshot()
    twin.set_optical_mode(OpticalMode.TEM)
    with pytest.raises(SafetyError):
        twin.restore(snap)
    assert twin.get_optical_mode() is OpticalMode.TEM
    twin.restore(snap, allow_mode_switch=True)
    assert twin.get_optical_mode() is OpticalMode.STEM


def test_acquire_in_tem_mode_raises_not_supported() -> None:
    twin = _twin()
    twin.set_optical_mode(OpticalMode.TEM)
    with pytest.raises(NotSupportedError):
        twin.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])


def test_close_is_idempotent_and_blocks_further_commands() -> None:
    twin = _twin()
    twin.close()
    twin.close()
    with pytest.raises(AdapterError):
        twin.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    with pytest.raises(AdapterError):
        twin.set_defocus(0.0)


def test_live_sink_receives_partials_and_final_frame() -> None:
    twin = _twin()
    calls: list[tuple[np.ndarray, dict]] = []
    twin.set_live_sink(lambda data, info: calls.append((data, dict(info))))
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])  # time_scale=0: no sleeps

    assert len(calls) >= 2  # at least one genuine partial before the complete frame
    rows_done = [info["rows_done"] for _data, info in calls]
    assert rows_done == sorted(rows_done)  # monotonically nondecreasing progress
    assert all(info["detector"] == "HAADF" for _data, info in calls)
    assert all(info["rows_total"] == 64 for _data, info in calls)

    early_data, early_info = calls[0]
    assert 0 < early_info["rows_done"] < 64
    assert early_info["fraction"] == pytest.approx(early_info["rows_done"] / 64)
    assert not early_data[early_info["rows_done"] :].any()  # unscanned rows dark
    assert np.array_equal(early_data[: early_info["rows_done"]], frame.data[: early_info["rows_done"]])

    last_data, last_info = calls[-1]
    assert last_info["fraction"] == 1.0
    assert last_info["rows_done"] == 64
    assert np.array_equal(last_data, frame.data)


def test_live_sink_exceptions_are_swallowed() -> None:
    twin = _twin()

    def bad_sink(data: np.ndarray, info: dict) -> None:
        raise RuntimeError("observer crashed")

    twin.set_live_sink(bad_sink)
    (frame,) = twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])
    assert frame.data.shape == (32, 32)  # observation must not perturb control
    twin.set_live_sink(None)
    twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])


def test_time_scale_paces_acquisition_and_settle_wall_time() -> None:
    time_scale = 0.5
    dwell = 7.8125e-4  # 16² px × dwell = 0.2 s scan; + 0.4 s overhead, × 0.5 → 0.3 s
    twin = TwinMicroscope(
        TwinBackendConfig(seed=11, particle_count=40, time_scale=time_scale)
    )
    settings = ScanSettings(size_px=16, dwell_time_s=dwell)
    expected = time_scale * (dwell * 16 * 16 + 0.4)

    start = time.perf_counter()
    twin.acquire_stem_frames(settings, ["HAADF"])
    elapsed = time.perf_counter() - start
    assert 0.5 * expected <= elapsed <= 3.0 * expected  # loose bounds, CI-safe

    start = time.perf_counter()
    twin.move_stage(StagePosition(x=1e-6))
    settle = time.perf_counter() - start
    assert settle >= 0.5 * time_scale * 0.3  # stage settle is paced too


def test_live_sink_and_pacing_do_not_perturb_determinism() -> None:
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    plain = _twin(seed=9)
    observed = _twin(seed=9)
    observed.set_live_sink(lambda data, info: None)
    # render_ideal is unchanged by sink presence...
    assert np.array_equal(plain.render_ideal(settings), observed.render_ideal(settings))
    # ...and pacing/reveal consumes no RNG: the Poisson streams stay in lockstep.
    plain_frame = plain.acquire_stem_frames(settings, ["HAADF"])[0]
    observed_frame = observed.acquire_stem_frames(settings, ["HAADF"])[0]
    assert np.array_equal(plain_frame.data, observed_frame.data)


def _sector_power_ratio(img: np.ndarray) -> float:
    """Anisotropy statistic: spectral power near the fx axis / near the fy axis.

    Blur elongated along x squeezes power off the fx direction, so the ratio
    drops; elongation along y raises it. Robust against the world's own
    feature anisotropy because tests compare against the same view's baseline.
    """
    n = img.shape[0]
    power = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    fy, fx = np.mgrid[0:n, 0:n]
    fy = fy - n // 2
    fx = fx - n // 2
    radius = np.hypot(fx, fy)
    band = (radius >= 12) & (radius <= n // 4)
    angle = np.abs(np.degrees(np.arctan2(fy, fx)))
    near_x = band & ((angle <= 25) | (angle >= 155))
    near_y = band & (np.abs(angle - 90) <= 25)
    return float(power[near_x].sum() / power[near_y].sum())


def test_control_values_round_trip_and_c1_aliases_defocus() -> None:
    twin = _twin()
    for name in ("A1.x", "A1.y", "B2.x", "B2.y", "A2.x", "A2.y"):
        assert twin.get_control_value(name) == pytest.approx(0.0, abs=1e-15)
    values = {
        "A1.x": 150e-9,
        "A1.y": -100e-9,
        "B2.x": 2e-6,
        "B2.y": -3e-6,
        "A2.x": 4e-6,
        "A2.y": 5e-6,
        "beam_tilt.x": 10e-3,
        "beam_tilt.y": -20e-3,
    }
    for name, value in values.items():
        twin.set_control_value(name, value)
    for name, value in values.items():
        assert twin.get_control_value(name) == pytest.approx(value)
    # C1 is the defocus: one source of truth in both directions.
    twin.set_control_value("C1", 2e-6)
    assert twin.get_defocus() == pytest.approx(2e-6)
    twin.set_defocus(-1e-6)
    assert twin.get_control_value("C1") == pytest.approx(-1e-6)


def test_unknown_control_name_raises_not_supported() -> None:
    twin = _twin()
    with pytest.raises(NotSupportedError):
        twin.get_control_value("C3")
    with pytest.raises(NotSupportedError):
        twin.set_control_value("C3", 1e-3)


def test_control_values_validate_ranges() -> None:
    twin = _twin()
    with pytest.raises(AdapterError):
        twin.set_control_value("A1.x", 2e-4)  # beyond the +/-1e-4 m optics clamp
    with pytest.raises(AdapterError):
        twin.set_control_value("C1", 2e-4)  # C1 inherits the defocus clamp
    twin.set_control_value("beam_tilt.x", 0.1)  # clamped, not refused
    assert twin.get_control_value("beam_tilt.x") == pytest.approx(50e-3)
    twin.set_control_value("beam_tilt.y", -0.1)
    assert twin.get_control_value("beam_tilt.y") == pytest.approx(-50e-3)


def test_a1_visibly_elongates_particles_along_encoded_azimuth() -> None:
    twin = _twin(seed=11)
    twin.set_field_of_view(1e-6)
    twin.set_defocus(5e-7)  # C1 background makes the astigmatic axes distinct
    settings = ScanSettings(size_px=256, dwell_time_s=1e-6)
    baseline = _sector_power_ratio(twin.render_ideal(settings))
    twin.set_control_value("A1.x", 2.5e-7)  # arg(A1)=0: elongation along x
    elongated_x = _sector_power_ratio(twin.render_ideal(settings))
    twin.set_control_value("A1.x", -2.5e-7)  # arg(A1)=pi: elongation along y
    elongated_y = _sector_power_ratio(twin.render_ideal(settings))
    assert elongated_x < 0.5 * baseline
    assert elongated_y > 1.5 * baseline


def test_beam_tilt_shifts_defocused_image() -> None:
    twin = _twin()
    twin.set_defocus(1e-6)
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    base = twin.render_ideal(settings)
    twin.set_control_value("beam_tilt.x", 20e-3)
    tilted = twin.render_ideal(settings)
    assert not np.allclose(base, tilted)  # C1*tau probe displacement moves the view


def test_snapshot_restore_covers_aberrations_and_tilt() -> None:
    twin = _twin()
    snap = twin.snapshot()
    assert snap.extra["aberrations"]["A1.x"] == pytest.approx(0.0, abs=1e-15)
    twin.set_control_value("A1.x", 150e-9)
    twin.set_control_value("B2.y", -2e-6)
    twin.set_control_value("beam_tilt.x", 5e-3)
    twin.restore(snap)
    assert twin.get_control_value("A1.x") == pytest.approx(0.0, abs=1e-15)
    assert twin.get_control_value("B2.y") == pytest.approx(0.0, abs=1e-15)
    assert twin.get_control_value("beam_tilt.x") == pytest.approx(0.0, abs=1e-15)
    # and a snapshot taken with tuned state restores that state
    twin.set_control_value("A1.y", -80e-9)
    tuned = twin.snapshot()
    twin.set_control_value("A1.y", 0.0)
    twin.restore(tuned)
    assert twin.get_control_value("A1.y") == pytest.approx(-80e-9)


def test_beam_shift_controls_are_the_typed_seam_spelled_as_strings() -> None:
    twin = _twin()
    assert twin.get_control_value("beam_shift.x") == pytest.approx(0.0, abs=1e-15)
    twin.set_control_value("beam_shift.x", 1.5e-6)
    twin.set_control_value("beam_shift.y", -2.5e-6)
    assert twin.get_beam_shift() == BeamShift(x=1.5e-6, y=-2.5e-6)
    assert twin.get_control_value("beam_shift.x") == pytest.approx(1.5e-6)
    assert twin.get_control_value("beam_shift.y") == pytest.approx(-2.5e-6)
    # Refused, never clamped: a silent clamp would hold the beam somewhere the
    # caller did not choose — possibly on the very region it was dodging.
    with pytest.raises(SafetyError, match="reach"):
        twin.set_control_value("beam_shift.x", 60e-6)
    assert twin.get_control_value("beam_shift.x") == pytest.approx(1.5e-6)


def test_beam_shift_reach_is_config() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=1, beam_shift_max_m=1e-6))
    with pytest.raises(SafetyError, match="beam_shift_max_m"):
        twin.set_beam_shift(BeamShift(x=0.8e-6, y=0.8e-6))  # 1.13 um radius: refused
    twin.set_beam_shift(BeamShift(x=0.6e-6, y=0.6e-6))  # 0.85 um: inside
    assert twin.get_beam_shift() == BeamShift(x=0.6e-6, y=0.6e-6)


def test_shift_relative_and_recentre_through_the_typed_seam() -> None:
    twin = _twin()
    twin.set_beam_shift(BeamShift(x=2e-6, y=-1e-6))
    twin.set_beam_shift(twin.get_beam_shift().offset(-0.5e-6, 0.25e-6))
    assert twin.get_control_value("beam_shift.x") == pytest.approx(1.5e-6)
    assert twin.get_control_value("beam_shift.y") == pytest.approx(-0.75e-6)
    twin.set_beam_shift(BeamShift())  # back to the beam-shift origin
    assert twin.get_beam_shift() == BeamShift()


def test_park_beam_refused_while_a_live_view_owns_the_probe() -> None:
    twin = _twin()
    twin.start_live_view(ScanSettings(size_px=16, dwell_time_s=1e-6), "HAADF")
    try:
        with pytest.raises(AdapterError):
            twin.park_beam(BeamShift(x=1e-6, y=0.0), dwell_s=0.0)
    finally:
        twin.stop_live_view()
    twin.park_beam(BeamShift(x=1e-6, y=0.0), dwell_s=0.0)  # generator released: legal again
    assert twin.is_beam_parked()
    assert twin.get_control_value("beam_shift.x") == pytest.approx(1e-6)
    twin.unpark_beam()


def test_beam_shift_translates_the_sampled_field_like_a_stage_move() -> None:
    # The scan rides on the probe, so a shifted beam displaces the whole
    # sampled field exactly as if the stage had moved with it (tilts zero).
    settings = ScanSettings(size_px=96, dwell_time_s=1e-6)
    shifted = _twin(seed=7)
    moved = _twin(seed=7)
    shifted.set_beam_shift(BeamShift(x=4e-7, y=-3e-7))
    moved.move_stage(StagePosition(x=4e-7, y=-3e-7))
    assert np.array_equal(shifted.render_ideal(settings), moved.render_ideal(settings))


def test_snapshot_restore_covers_the_resting_probe_through_the_typed_field() -> None:
    twin = _twin()
    snap = twin.snapshot()
    assert snap.beam_shift == BeamShift()
    assert "beam_shift.x" not in snap.extra["aberrations"]  # one carrier, not two
    twin.set_beam_shift(BeamShift(x=3e-6, y=-2e-6))
    twin.restore(snap)  # save->operate->restore puts the probe back
    assert twin.get_control_value("beam_shift.x") == pytest.approx(0.0, abs=1e-15)
    assert twin.get_control_value("beam_shift.y") == pytest.approx(0.0, abs=1e-15)


def test_aberrated_render_is_deterministic_across_instances() -> None:
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    a = _twin(seed=3)
    b = _twin(seed=3)
    for twin in (a, b):
        twin.set_control_value("A1.x", 2e-7)
        twin.set_control_value("B2.x", 3e-6)
        twin.set_control_value("beam_tilt.y", 4e-3)
    assert np.array_equal(a.render_ideal(settings), b.render_ideal(settings))


def test_set_control_value_emits_command_event() -> None:
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(events.append)
    twin = _twin(events=bus)
    events.clear()
    twin.set_control_value("A1.x", 1e-7)
    commands = [e for e in events if e.kind == "command"]
    assert len(commands) == 1
    assert commands[0].payload == {
        "name": "set_control_value",
        "control": "A1.x",
        "value": pytest.approx(1e-7),
    }


def test_twin_emits_command_events() -> None:
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(events.append)
    twin = _twin(events=bus)
    events.clear()  # ignore anything emitted during construction
    twin.set_defocus(2e-6)
    twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])
    commands = [e for e in events if e.kind == "command"]
    assert commands, "expected command events from the twin adapter"
    assert all(e.source == "adapter.twin" for e in commands)
    assert all("name" in e.payload for e in commands)


# -- scan regions: a sub-rectangle of the field, scanned in place ------------


def test_scan_region_refuses_a_box_that_leaves_the_field() -> None:
    ScanRegion(left=0.5, top=0.5, width=0.5, height=0.5)  # exactly the corner is fine
    for bad in (
        {"left": -0.1},
        {"top": -1e-3},
        {"width": 0.0},
        {"height": -0.2},
        {"left": 0.6, "width": 0.5},
        {"top": 0.6, "height": 0.5},
    ):
        with pytest.raises(ValidationError):
            ScanRegion(**bad)


def test_scan_region_pixel_slice_rounds_and_keeps_at_least_one_pixel() -> None:
    rows, cols = ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25).pixel_slice(64)
    assert (rows.start, rows.stop) == (32, 48)
    assert (cols.start, cols.stop) == (16, 48)
    # A strip thinner than one pixel still scans one pixel, never none.
    rows, cols = ScanRegion(left=0.5, top=0.5, width=1e-4, height=1e-4).pixel_slice(64)
    assert (rows.stop - rows.start, cols.stop - cols.start) == (1, 1)
    # Hard against the far edge, the one pixel is the last one.
    rows, cols = ScanRegion(left=0.9999, top=0.9999, width=1e-4, height=1e-4).pixel_slice(64)
    assert (rows.start, rows.stop) == (63, 64)
    assert (cols.start, cols.stop) == (63, 64)
    # The default region is the whole raster.
    rows, cols = ScanRegion().pixel_slice(64)
    assert (rows.start, rows.stop, cols.start, cols.stop) == (0, 64, 0, 64)


def test_region_render_is_exactly_the_crop_of_the_full_frame() -> None:
    twin = _twin()
    region = ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25)
    full = twin.render_ideal(ScanSettings(size_px=128, dwell_time_s=1e-6))
    crop = twin.render_ideal(ScanSettings(size_px=128, dwell_time_s=1e-6, region=region))
    rows, cols = region.pixel_slice(128)
    assert crop.shape == (32, 64)
    assert np.array_equal(crop, full[rows, cols])


def test_region_acquisition_returns_the_crop_and_records_the_region() -> None:
    twin = _twin()
    region = ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25)
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6, region=region)
    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
    assert frame.data.shape == (32, 64)
    assert frame.data.dtype == np.uint16
    # Geometry stays recoverable: the full field and the full-frame pitch.
    assert frame.metadata.field_of_view_m == pytest.approx(2e-6)
    assert frame.metadata.pixel_size_m == pytest.approx(2e-6 / 128)
    assert frame.metadata.extra["region"] == region.model_dump()
    # A blanked region scan is the same shape, and no frame claims a region
    # it was not given.
    twin.blank_beam()
    (blanked,) = twin.acquire_stem_frames(settings, ["HAADF"])
    assert blanked.data.shape == (32, 64)
    twin.unblank_beam()
    (whole,) = twin.acquire_stem_frames(
        ScanSettings(size_px=128, dwell_time_s=1e-6), ["HAADF"]
    )
    assert whole.data.shape == (128, 128)
    assert "region" not in whole.metadata.extra


def test_a_completed_region_frame_reaches_the_sink_with_its_region() -> None:
    """A crop placed by stage and field of view alone would be stretched over
    the whole field, and the sink never sees the frame's metadata."""
    twin = _twin()
    seen: list[dict] = []
    twin.set_live_sink(lambda data, info: seen.append(info))
    region = ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25)
    twin.acquire_stem_frames(
        ScanSettings(size_px=64, dwell_time_s=1e-6, region=region), ["HAADF"]
    )
    completed = [info for info in seen if info.get("completed")]
    assert completed and completed[-1]["region"] == region.model_dump()
    assert completed[-1]["fov_m"] == pytest.approx(2e-6)

    seen.clear()
    twin.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    completed = [info for info in seen if info.get("completed")]
    assert completed and "region" not in completed[-1]


def test_region_scan_doses_only_the_region() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=5, particle_count=40, dose_from_imaging=True))
    fov = twin.get_field_of_view()
    region = ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25)
    before = twin.render_ideal(ScanSettings(size_px=64, dwell_time_s=1e-6))
    twin.acquire_stem_frames(
        ScanSettings(size_px=64, dwell_time_s=1e-1, region=region), ["HAADF"]
    )
    assert twin.dose_ledger() == {"points": 0, "scans": 1}

    half = fov / 2.0
    x0, y0, x1, y1, per_m2 = twin._dose_rects[-1]
    assert (x0, x1) == (pytest.approx(-half + 0.25 * fov), pytest.approx(-half + 0.75 * fov))
    assert (y0, y1) == (pytest.approx(0.0), pytest.approx(0.25 * fov))
    # The density is the full-frame pitch's: a region shortens the raster,
    # it does not change how tightly the pixels sit.
    assert per_m2 == pytest.approx(1e-1 / (fov / 64) ** 2)

    # And the ledger is not a bookkeeping fiction: the sample thins where the
    # beam swept. What little bleeds outside is the probe PSF's tails, which
    # is physics, not bookkeeping — so the test bounds it rather than
    # demanding an impossible zero.
    after = twin.render_ideal(ScanSettings(size_px=64, dwell_time_s=1e-6))
    rows, cols = region.pixel_slice(64)
    outside = np.ones((64, 64), dtype=bool)
    outside[rows, cols] = False
    thinned = 1.0 - after[rows, cols].mean() / before[rows, cols].mean()
    bled = 1.0 - after[outside].mean() / before[outside].mean()
    assert thinned > 1e-3
    assert bled < thinned / 20.0


def test_twin_timing_overheads_come_from_its_config() -> None:
    assert _twin().timing_overheads() == TimingOverheads(park_s=0.0, scan_s=0.0)
    paced = TwinMicroscope(TwinBackendConfig(park_overhead_s=1e-3, scan_overhead_s=0.2))
    assert paced.timing_overheads() == TimingOverheads(park_s=1e-3, scan_s=0.2)
    # Unset, the scan overhead is the one the twin's own pacing sleeps for, so
    # an estimate on a paced twin is its wall time instead of understating it
    # by 0.4 s a pass. A park still costs nothing: nothing has to move.
    realistic = TwinMicroscope(TwinBackendConfig(time_scale=1.0))
    assert realistic.timing_overheads() == TimingOverheads(park_s=0.0, scan_s=0.4)
    assert TwinMicroscope(
        TwinBackendConfig(time_scale=0.5)
    ).timing_overheads() == TimingOverheads(park_s=0.0, scan_s=0.2)
    # An explicit number is a measurement, and a measurement is never overruled.
    named = TwinMicroscope(TwinBackendConfig(time_scale=1.0, scan_overhead_s=0.05))
    assert named.timing_overheads() == TimingOverheads(park_s=0.0, scan_s=0.05)


def test_a_region_scan_is_paced_as_the_crop_it_sweeps_not_the_whole_raster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A region is a shorter scan at the same magnification — and is paced as one.

    Priced as a full frame, a 20-pass patterning region at 4 µs on a 4096
    raster took twenty minutes on a realistically paced twin while its own
    estimate said seconds. The sleeps are recorded rather than slept, so the
    test asserts the duration instead of enduring it.
    """
    from autoacem.adapters import twin as twin_module

    slept: list[float] = []
    monkeypatch.setattr(
        twin_module.time, "sleep", lambda seconds: slept.append(float(seconds))
    )
    twin = TwinMicroscope(TwinBackendConfig(seed=5, particle_count=40, time_scale=1.0))
    region = ScanRegion(left=0.25, top=0.25, width=0.125, height=0.125)
    settings = ScanSettings(size_px=512, dwell_time_s=1e-4, region=region)

    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
    assert frame.data.shape == (64, 64)
    swept = 64 * 64 * 1e-4
    assert sum(slept) == pytest.approx(swept + 0.4)  # the crop, plus the set-up
    assert sum(slept) < 0.05 * (512 * 512 * 1e-4)  # not the raster it was cut from

    slept.clear()
    twin.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-4), ["HAADF"])
    assert sum(slept) == pytest.approx(swept + 0.4)  # the same 64² of beam time
