"""The diffraction plane: one stationary probe, one camera, one frame."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    ACEM_CAMERAS,
    CameraGeometry,
    HybridBackendConfig,
    TwinBackendConfig,
    TwinClockConfig,
    TwinNoiseConfig,
)
from autoacem.data.store import DataStore
from autoacem.errors import AdapterError, NotSupportedError
from autoacem.instrument.microscope import Microscope
from autoacem.instrument.types import BeamShift, DiffractionSettings, ScanSettings
from autoacem.physics import Aberrations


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
        "camera_length_m": 0.270,
    }
    values.update(updates)
    return TwinBackendConfig(**values)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def twin() -> TwinMicroscope:
    # The draw this test was measured on: one shared stream (keyed_noise off, DESIGN §3.44).
    scope = TwinMicroscope(_wave_config(models={"keyed_noise": False}))
    scope.set_defocus(20e-9)  # a Ronchigram wants a shadow image, not a point probe
    scope.set_field_of_view(2e-9)
    return scope


def test_the_camera_table_is_this_columns_and_the_unmeasured_rows_say_so() -> None:
    names = [c.name for c in ACEM_CAMERAS]
    assert names == ["EMPAD", "Flucam", "BM-Ceta"]
    by_name = {c.name: c for c in ACEM_CAMERAS}
    empad = by_name["EMPAD"]
    assert empad.shape == (128, 128)
    # The EMPAD is MEASURED (at a nominal 270 mm): 1.689 mrad per pixel,
    # 108.1 mrad at the edge.
    assert not empad.provisional
    assert empad.max_angle_rad == pytest.approx(0.1081)
    assert empad.reference_camera_length_m == 0.270
    assert empad.angular_pixel_at(0.270) == pytest.approx((1.689e-3, 1.689e-3), rel=1e-3)
    # Its response is the data's too — 155 ADU per electron, no offset, a
    # 6.2 ADU readout — and keeps its own flag until a dark frame is taken.
    assert empad.has_response and empad.response_provisional
    assert (empad.gain_counts_per_e, empad.offset_counts, empad.readout_sigma_counts) == (
        155.06,
        0.0,
        6.20,
    )
    # The other two cameras' maximum angles are still stand-ins, and they
    # carry no response of their own: the shared noise block serves them.
    assert by_name["Flucam"].provisional and by_name["BM-Ceta"].provisional
    assert not by_name["Flucam"].has_response and not by_name["BM-Ceta"].has_response
    with pytest.raises(ValidationError, match="three numbers or none"):
        CameraGeometry(name="half", shape=(128, 128), max_angle_rad=0.05, gain_counts_per_e=10.0)
    assert TwinBackendConfig().cameras == ACEM_CAMERAS
    assert TwinBackendConfig().max_4d_bytes == 512 * 1024 * 1024
    with pytest.raises(ValidationError):
        CameraGeometry(name="bad", shape=(0, 128), max_angle_rad=0.05)
    with pytest.raises(ValidationError):
        CameraGeometry(name="bad", shape=(128, 128), max_angle_rad=0.0)


def test_a_cameras_maximum_angle_follows_the_camera_length() -> None:
    empad = next(c for c in ACEM_CAMERAS if c.name == "EMPAD")
    assert empad.max_angle_at(0.270) == pytest.approx(0.1081)
    assert empad.max_angle_at(0.140) == pytest.approx(0.1081 * 270 / 140)
    # The two camera lengths that move the
    # ptychographic information limit, 132.7 mrad at 220 mm and 166.8 at 175.
    assert empad.max_angle_at(0.220) == pytest.approx(0.1327, rel=1e-3)
    assert empad.max_angle_at(0.175) == pytest.approx(0.1668, rel=1e-3)
    with pytest.raises(ValueError, match="positive"):
        empad.max_angle_at(0.0)


def test_a_ronchigram_of_mos2_carries_lattice_modulation_inside_the_disc(
    twin: TwinMicroscope,
) -> None:
    frame = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=2e-4))
    assert frame.data.shape == (128, 128) and frame.data.dtype == np.float32  # ADU, no well
    pixel_y, pixel_x = frame.metadata.extra["angular_pixel_rad"]
    centre = 128 // 2
    yy, xx = np.mgrid[0:128, 0:128]
    radius = np.hypot((yy - centre + 0.5) * pixel_y, (xx - centre + 0.5) * pixel_x)
    disc = frame.data[radius <= 0.030 * 0.9].astype(np.float64)
    outside = frame.data[(radius > 0.030 * 1.15) & (radius <= 0.045)].astype(np.float64)
    assert disc.mean() > 20.0 * max(outside.mean(), 1e-12)  # a bright disc, faint beyond
    assert disc.std() / disc.mean() > 0.05  # the lattice modulates the shadow image
    assert 0.0 < disc.mean() < 65535.0  # counts, not saturation


def test_the_frame_records_the_camera_the_pixels_and_the_angles(twin: TwinMicroscope) -> None:
    frame = twin.acquire_diffraction(
        DiffractionSettings(camera="EMPAD", exposure_s=1e-4, position=BeamShift(x=1e-10))
    )
    meta = frame.metadata
    assert meta.detector == "EMPAD"
    assert meta.extra["plane"] == "diffraction"
    assert meta.camera_length_m == pytest.approx(0.270)
    assert meta.collection_angles_rad == pytest.approx((0.0, 0.1081))
    assert meta.extra["max_angle_rad"] == pytest.approx(0.1081)
    assert meta.extra["aperture_rad"] == pytest.approx(0.030)
    assert meta.extra["position"] == {"x": pytest.approx(1e-10), "y": pytest.approx(0.0)}
    assert meta.extra["angular_pixel_rad"] == pytest.approx((2 * 0.1081 / 128, 2 * 0.1081 / 128))
    assert meta.extra["angular_pixel_rad"][1] == pytest.approx(1.689e-3, rel=1e-3)
    # The counts are float32 ADU, and the record says what they went through.
    assert frame.data.dtype == np.float32
    assert meta.extra["camera_response"] == {
        "gain_counts_per_e": 155.06,
        "offset_counts": 0.0,
        "readout_sigma_counts": 6.2,
        "provisional": True,
    }
    # The pattern's own pixel is the supercell's lambda/L, and it is coarser
    # than the camera's here: the renderer's grid is the twin's truth (DESIGN
    # §3.42), so a scorer can tell an interpolated pattern from a binned one.
    assert "pattern_pixel_rad" not in meta.extra
    pattern_y, pattern_x = twin.frame_truth(frame)["pattern_pixel_rad"]
    assert pattern_x > meta.extra["angular_pixel_rad"][1]
    assert pattern_y < pattern_x  # the cell is longer along y
    assert meta.dwell_time_s == pytest.approx(1e-4)
    assert meta.pixel_size_m == 0.0  # a diffraction frame has no real-space pixel
    assert "twin_time_s" in meta.extra and "aberrations" in meta.extra


def test_counts_scale_with_exposure_and_the_empad_has_no_16_bit_well(
    twin: TwinMicroscope,
) -> None:
    short = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    long = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=2e-4))
    assert short.data.dtype == np.float32
    assert float(long.data.mean()) == pytest.approx(2.0 * float(short.data.mean()), rel=0.05)
    # 30 pA for 2 s is 3.7e8 electrons at 155 ADU each: the brightest pixel
    # holds far more than a 16-bit well, and the EMPAD's 10^6:1 range
    # reads it — so must the twin, in float32.
    flooded = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=2.0))
    assert float(flooded.data.max()) > 65535.0
    assert float(flooded.data.min()) >= 0.0


def test_the_empad_shape_holds_at_both_camera_lengths_and_the_angle_scales(
    twin: TwinMicroscope,
) -> None:
    at_270 = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    twin.set_camera_length(0.140)
    try:
        at_140 = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    finally:
        twin.set_camera_length(0.270)
    assert at_140.data.shape == at_270.data.shape == (128, 128)
    assert at_140.metadata.extra["max_angle_rad"] == pytest.approx(0.1081 * 270 / 140)
    # The same disc over a wider angular window covers fewer pixels.
    assert float(at_140.data.mean()) < float(at_270.data.mean())


def test_the_clock_advances_by_the_exposure_and_the_overhead() -> None:
    twin = TwinMicroscope(_wave_config(clock=TwinClockConfig(acquire_overhead_s=0.4)))
    twin.set_field_of_view(2e-9)
    before = twin.twin_time_s
    frame = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=5e-3))
    assert frame.metadata.extra["twin_time_s"] == pytest.approx(before)
    assert twin.twin_time_s == pytest.approx(before + 5e-3 + 0.4)


def test_analytic_physics_refuses_the_diffraction_plane() -> None:
    analytic = TwinMicroscope(TwinBackendConfig(seed=1))
    with pytest.raises(NotSupportedError, match="analytic"):
        analytic.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))


def test_an_unknown_camera_is_refused_by_name(twin: TwinMicroscope) -> None:
    with pytest.raises(AdapterError) as caught:
        twin.acquire_diffraction(DiffractionSettings(camera="Ceta", exposure_s=1e-4))
    assert "Ceta" in str(caught.value) and "BM-Ceta" in str(caught.value)


def test_the_abc_default_refuses() -> None:
    class _Bare(TwinMicroscope):
        def acquire_diffraction(self, settings: DiffractionSettings):
            return Microscope.acquire_diffraction(self, settings)

    bare = _Bare(_wave_config())
    with pytest.raises(NotSupportedError, match="diffraction"):
        bare.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))


def test_scan_noise_does_not_reach_a_stationary_probe() -> None:
    """Nothing sweeps a parked probe, so the scan generator's jitter is not its own.

    And because the term is switched off rather than drawn and thrown away,
    a scan-noise-only twin's random stream is exactly a noiseless twin's:
    the two frames are bit-identical, not merely close.
    """
    quiet = TwinMicroscope(_wave_config())
    jittery = TwinMicroscope(_wave_config(noise=TwinNoiseConfig(scan_noise_rms_m=5e-11)))
    settings = DiffractionSettings(camera="EMPAD", exposure_s=1e-4)
    assert np.array_equal(
        quiet.acquire_diffraction(settings).data, jittery.acquire_diffraction(settings).data
    )


def test_drift_moves_the_probe_and_scan_noise_still_does_not() -> None:
    drift = TwinNoiseConfig(drift_velocity_m_per_s=(2e-9, 1e-9))
    jittery_drift = drift.model_copy(update={"scan_noise_rms_m": 5e-11})
    drifting = TwinMicroscope(_wave_config(noise=drift))
    both = TwinMicroscope(_wave_config(noise=jittery_drift))
    still = TwinMicroscope(_wave_config())
    # Twelve milliseconds of parking is 24 pm of drift here — a fifth of a
    # sulphur column, and a visibly different shadow image.
    settings = DiffractionSettings(camera="EMPAD", exposure_s=1e-4)
    for scope in (drifting, both, still):
        scope.set_defocus(20e-9)
        scope.park_beam(BeamShift(), 12e-3)
    drifted = drifting.acquire_diffraction(settings).data
    assert np.array_equal(drifted, both.acquire_diffraction(settings).data)
    assert not np.array_equal(drifted, still.acquire_diffraction(settings).data)


def test_a_blanked_exposure_is_a_dark_frame_at_the_scans_own_baseline() -> None:
    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(2e-9)
    twin.blank_beam()
    frame = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    assert frame.metadata.is_beam_blanked
    # The same baseline a blanked scan reads (twin._BLANKED_MEAN_COUNTS = 1
    # electron), drawn from Poisson and put through the EMPAD's own 155 ADU
    # per electron: a camera's dark frame is not a field of zeros.
    gain = frame.metadata.extra["camera_response"]["gain_counts_per_e"]
    assert gain == 155.06
    assert float(frame.data.mean()) == pytest.approx(1.0 * gain, rel=0.03)
    assert float(frame.data.max()) < 20 * gain


def test_a_live_view_holds_the_generator_and_a_parked_probe_stays_put(
    twin: TwinMicroscope,
) -> None:
    settings = DiffractionSettings(camera="EMPAD", exposure_s=1e-4)
    twin.start_live_view(ScanSettings(size_px=16, dwell_time_s=1e-6), "HAADF")
    try:
        with pytest.raises(AdapterError, match="live view"):
            twin.acquire_diffraction(settings)
    finally:
        twin.stop_live_view()
    twin.park_beam(BeamShift(x=2e-10), 0.0)
    try:
        with pytest.raises(AdapterError, match="parked"):
            twin.acquire_diffraction(
                DiffractionSettings(camera="EMPAD", exposure_s=1e-4, position=BeamShift(y=1e-10))
            )
        # Without a position of its own the exposure is where the park put it.
        parked = twin.acquire_diffraction(settings)
        assert parked.metadata.extra["position"] == {"x": pytest.approx(2e-10), "y": 0.0}
    finally:
        twin.unpark_beam()


def test_a_camera_outside_the_band_is_refused_at_the_call_not_on_the_first_block(
    twin: TwinMicroscope,
) -> None:
    """The refusal must land before a caller commits memory to a 4D dataset."""
    renderer = twin._wave
    assert renderer is not None
    with pytest.raises(AdapterError, match="outside the .* band"):
        renderer.diffraction(
            np.zeros((1, 2)),
            aberrations=Aberrations(),
            tilt_rad=(0.0, 0.0),
            camera_length_m=0.270,
            max_angle_rad=5.0,
            shape=(128, 128),
        )
    with pytest.raises(AdapterError, match="pixel shape"):
        renderer.diffraction(
            np.zeros((1, 2)),
            aberrations=Aberrations(),
            tilt_rad=(0.0, 0.0),
            camera_length_m=0.270,
            max_angle_rad=0.050,
            shape=(0, 128),
        )


def test_the_hybrid_forwards_to_its_twin() -> None:
    inner = TwinMicroscope(TwinBackendConfig(seed=1))
    wave = TwinMicroscope(_wave_config())
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fakes"), inner=inner, twin=wave)
    try:
        frame = hybrid.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
        assert frame.data.shape == (128, 128)
        assert frame.metadata.extra["source"] == "hybrid"
        assert frame.metadata.extra["plane"] == "diffraction"
    finally:
        hybrid.close()


def test_the_mode_locked_proxy_forwards_the_acquisition() -> None:
    """An unforwarded method silently answers from the ABC — with a refusal."""
    from autoacem.recipes.engine import ModeLockedMicroscope

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(2e-9)
    proxy = ModeLockedMicroscope(twin)
    frame = proxy.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    assert frame.data.shape == (128, 128)


def test_a_diffraction_frame_goes_through_the_datastore(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    store = DataStore(tmp_path)
    frame = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    key = store.put_frames("ronchigram", [frame])
    (read_back,) = store.read_frames(key)
    assert np.array_equal(read_back.data, frame.data)
    assert read_back.metadata.extra["plane"] == "diffraction"
    assert read_back.metadata.extra["angular_pixel_rad"] == pytest.approx(
        frame.metadata.extra["angular_pixel_rad"]
    )


def test_a_stationary_probe_is_foreshortened_exactly_as_the_4d_raster_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tilted stage foreshortens the probe, not only the raster around it.

    ``_render_canvas`` and ``acquire_4d`` sample the world foreshortened by
    cos(tilt); a stationary probe that did not would land somewhere the same
    field never sampled — at alpha = 0.5 the probe sat at y = 3.000 nm while
    the 4D scan of that field was centred on 3.418 nm. One helper now, and
    this is the test that says so: the probe's crystal-frame position is the
    centre of the 2x2 raster of the same field, to a picometre's millionth.

    The foreshortening is about the stage position, where the tilt axis
    crosses the beam: the probe's beam shift foreshortens and the
    stage position does not move. Scaling about the stage's origin had put an
    unshifted probe here 0.418 nm off the stage position in y.
    """
    from autoacem.adapters import wave_renderer
    from autoacem.instrument.types import FourDSettings, StagePosition

    seen: list[np.ndarray] = []
    real = wave_renderer.WaveRenderer.diffraction

    def spy(self: object, probe_positions: object, **kwargs: object) -> object:
        seen.append(np.asarray(probe_positions, dtype=np.float64).copy())
        return real(self, probe_positions, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(wave_renderer.WaveRenderer, "diffraction", spy)

    def _positions(tilt: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        scope = TwinMicroscope(_wave_config())
        scope.set_field_of_view(2e-9)
        scope.move_stage(StagePosition(x=2e-9, y=3e-9, **tilt))
        scope.set_beam_shift(BeamShift(x=0.4e-9, y=-0.6e-9))
        seen.clear()
        scope.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
        probe = seen[-1][0]
        seen.clear()
        scope.acquire_4d(FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
        raster = np.concatenate(seen).mean(axis=0)
        return probe, raster

    probe, raster = _positions({"alpha": 0.5, "beta": 0.3})
    assert probe == pytest.approx(raster, abs=1e-12)
    # And it really is a projection, not a no-op that happens to agree: the
    # shift foreshortens, about a stage position that stays where it is.
    assert probe == pytest.approx(
        np.array([2e-9 + 0.4e-9 / np.cos(0.3), 3e-9 - 0.6e-9 / np.cos(0.5)]), abs=1e-18
    )

    flat_probe, flat_raster = _positions({})
    assert flat_probe == pytest.approx(flat_raster, abs=1e-12)
    assert flat_probe == pytest.approx(np.array([2e-9 + 0.4e-9, 3e-9 - 0.6e-9]), abs=1e-18)


def test_an_exposure_is_dose_and_a_blanked_one_is_not() -> None:
    """The probe rests on the sample for the exposure: that is what a park is.

    Same guard as ``park_beam``'s, so a blanked exposure — a dark frame, not a
    refusal — deposits nothing, and the ledger counts what the beam did.
    """
    scope = TwinMicroscope(_wave_config())
    scope.set_field_of_view(2e-9)
    assert scope.dose_ledger() == {"points": 0, "scans": 0}
    scope.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    assert scope.dose_ledger() == {"points": 1, "scans": 0}
    scope.blank_beam()
    scope.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    assert scope.dose_ledger() == {"points": 1, "scans": 0}  # a dark frame is a dry one
    scope.unblank_beam()
    scope.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    assert scope.dose_ledger() == {"points": 2, "scans": 0}


def test_clearing_the_renderer_drops_the_band_grids_too() -> None:
    """A deliberate flush means all of it, including the cache nothing evicts.

    ``_stacks`` is an LRU and evicts on its own; ``_grids`` is a plain dict
    keyed by the scattering band, so a ``clear()`` that left it behind would
    keep the one cache with no bound on it.
    """
    scope = TwinMicroscope(_wave_config())
    scope.set_field_of_view(2e-9)
    scope.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    scope.render_ideal(ScanSettings(size_px=16, dwell_time_s=1e-6))
    renderer = scope._wave
    assert renderer is not None
    assert renderer._grids and renderer._stacks
    renderer.clear()
    assert not renderer._grids and not renderer._stacks


def test_the_bright_field_disc_of_the_columns_probe_is_the_sites_own_pixel_radius() -> None:
    """The 21.3 mrad disc of a real EMPAD frame is 12.62 px in radius.

    The one test here against a real camera rather than against ourselves: the
    twin's EMPAD, at the column's 270 mm, must draw the column's own probe
    the size the real detector recorded it. 21.3 mrad / 1.689 mrad per pixel
    is 12.61 px; the half-maximum radius of the radial profile is measured
    off the camera-resampled pattern, crop and resample included.
    """
    twin = TwinMicroscope(_wave_config(aperture_rad=21.3e-3))
    twin.set_defocus(0.0)
    twin.set_field_of_view(2e-9)
    frame = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-2))
    data = np.asarray(frame.data, dtype=np.float64)
    yy, xx = np.mgrid[0:128, 0:128]
    radius = np.hypot(yy - 63.5, xx - 63.5)  # the axis falls between pixels 63 and 64
    edges = np.arange(0, 41, dtype=np.float64)
    profile = np.array([data[(radius >= lo) & (radius < hi)].mean() for lo, hi in pairwise(edges)])
    plateau = float(profile[:8].mean())
    below = int(np.argmax(profile < 0.5 * plateau))  # first bin under half maximum
    assert 8 < below < 20
    # Linear interpolation between the last bin above and the first below.
    hi_v, lo_v = profile[below - 1], profile[below]
    half_radius = (below - 0.5) + (hi_v - 0.5 * plateau) / (hi_v - lo_v)
    assert half_radius == pytest.approx(12.62, abs=0.5)
