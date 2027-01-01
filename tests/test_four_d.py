"""A small scan into the diffraction plane: one pattern per probe position."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import AtomicSample
from autoacem.config import (
    ACEM_CAMERAS,
    CameraGeometry,
    HybridBackendConfig,
    TwinBackendConfig,
    TwinClockConfig,
    TwinNoiseConfig,
)
from autoacem.data.store import DataStore
from autoacem.errors import AdapterError, DataStoreError, NotSupportedError
from autoacem.events import EventBus
from autoacem.instrument.microscope import Microscope
from autoacem.instrument.types import (
    FourDSettings,
    ScanRegion,
    ScanSettings,
    StagePosition,
)
from autoacem.physics import Aberrations
from autoacem.physics.wave.detectors import Pixelated
from autoacem.physics.wave.grid import Grid
from autoacem.physics.wave.scan import ronchigram
from autoacem.recipes.engine import Engine, ModeLockedMicroscope, Recipe, RecipeContext

_ELECTRON_CHARGE_C = 1.602176634e-19
#: The band WaveRenderer builds at 140 mm for this detector table (DESIGN §3.13).
_BAND_RAD = 0.240
#: Dwell of the shared scan, deliberately long for a 4D acquisition. These
#: tests compare a Poisson DRAW against the pattern it was drawn from, so the
#: dose has to put the shot noise well under the structure being checked. At
#: the twin's 30 pA the beam lands in ~1400 camera pixels inside the 30 mrad
#: disc, so 10 ms is ~1.3 kilocounts per lit pixel and the frame is a picture
#: of the pattern rather than of its own noise. A realistic 20 us dwell is
#: 2.7 counts per pixel there — an honest EMPAD frame, and useless as a
#: reference: measured over the same pixels the
#: per-pixel correlation is 0.40 at 20 us and 0.995 at 10 ms, and the BF-disc
#: correlation of the third test 0.56 and 0.98. The scan's COST is unchanged
#: (one multislice per position); only the virtual clock notices.
_DWELL_S = 1e-2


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
        # One twin serves the module, so its clock runs on between tests: the cold FEG's fall
        # (DESIGN §3.46) pinned off, and the declared current is the one each test reads.
        "models": {"cold_feg": False},
    }
    values.update(updates)
    return TwinBackendConfig(**values)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def twin() -> TwinMicroscope:
    scope = TwinMicroscope(_wave_config())
    scope.set_defocus(0.0)
    scope.set_field_of_view(1e-9)
    return scope


@pytest.fixture(scope="module")
def series(twin: TwinMicroscope):
    return twin.acquire_4d(
        FourDSettings(camera="EMPAD", size_px=16, dwell_time_s=_DWELL_S)
    ).collect()


def test_a_small_scan_returns_a_frame_per_position_in_scan_order(series) -> None:
    assert len(series) == 256
    assert series.scan_shape == (16, 16)
    assert series.pattern_shape == (128, 128)
    assert series.key is None  # the adapter does not store; the driver does
    first, last = series.frames[0], series.frames[-1]
    assert first.data.dtype == np.float32  # a camera frame: the EMPAD's own ADU, no well
    assert first.metadata.extra["scan_index"] == (0, 0)
    assert last.metadata.extra["scan_index"] == (15, 15)
    assert series.frames[17].metadata.extra["scan_index"] == (1, 1)
    # Scan order is row-major over a 1 nm field at a 1/16 nm pitch.
    x0, y0 = first.metadata.extra["scan_position_m"]
    x1, y1 = series.frames[1].metadata.extra["scan_position_m"]
    assert x1 - x0 == pytest.approx(1e-9 / 16)
    assert y1 == pytest.approx(y0)
    assert first.metadata.extra["plane"] == "diffraction"
    assert first.metadata.detector == "EMPAD"
    assert first.metadata.dwell_time_s == pytest.approx(_DWELL_S)
    assert first.metadata.extra["scan_pixel_size_m"] == pytest.approx(1e-9 / 16)
    # ADU in float32: the EMPAD has no 16-bit well, so a 10 ms pattern's brightest
    # pixel sits far above 65535 and nothing is clipped or saturated.
    assert np.isfinite(first.data).all() and float(first.data.max()) > 65535.0
    # Each frame owns its record: one shared dict would make a consumer
    # editing one frame's aberrations edit all 256 of them.
    assert first.metadata.extra["aberrations"] == last.metadata.extra["aberrations"]
    assert first.metadata.extra["aberrations"] is not last.metadata.extra["aberrations"]


def test_a_frame_is_the_kernels_own_pattern_on_the_cameras_grid(
    twin: TwinMicroscope, series
) -> None:
    """One diffraction pattern, two ways to count it.

    The twin's frame and a fresh direct-multislice Ronchigram at the same
    probe position, put through the same crop and resample and the same
    counts arithmetic. Everything but the Poisson draw is shared, so they
    agree on the total to well within a percent.
    """
    frame = series.frames[5 * 16 + 7]
    x_m, y_m = frame.metadata.extra["scan_position_m"]
    max_angle = frame.metadata.extra["max_angle_rad"]
    sample = AtomicSample.from_spec(twin.current_sample())
    grid = Grid.for_structure(sample.crystal, 80e3, _BAND_RAD, multiple_of=2)
    pattern, pattern_pixel = ronchigram(
        sample.crystal, grid, 80e3, 0.030, Aberrations(), (x_m * 1e10, y_m * 1e10), max_angle
    )
    assert pattern_pixel == pytest.approx(twin.frame_truth(frame)["pattern_pixel_rad"])
    camera, camera_pixel = Pixelated(max_angle).resample(pattern, pattern_pixel, (128, 128))
    assert camera_pixel == pytest.approx(frame.metadata.extra["angular_pixel_rad"])
    electrons = 30e-12 / _ELECTRON_CHARGE_C * _DWELL_S
    gain = frame.metadata.extra["camera_response"]["gain_counts_per_e"]  # the EMPAD's 155 ADU/e
    expected_e = np.asarray(camera, dtype=np.float64) * electrons
    expected = expected_e * gain
    assert float(frame.data.sum()) == pytest.approx(float(expected.sum()), rel=0.01)
    bright = expected_e > 100.0
    assert bright.sum() > 100
    assert float(np.corrcoef(frame.data[bright], expected[bright])[0, 1]) > 0.99
    # And most of the beam is inside the camera: a monolayer scatters little.
    assert 0.85 < float(expected_e.sum()) / electrons <= 1.0


def test_the_bright_field_disc_sums_to_the_twins_own_bf_image(twin: TwinMicroscope, series) -> None:
    """Summing the disc IS the BF-S signal — computed the pixelated way.

    The shape transfers and the absolute level does not: this sum comes from
    direct multislice, the twin's BF-S image from the PRISM S-matrix, whose
    L/f window truncates the exit wave and quantises the 15 mrad disc edge at
    lambda*f/L = 8.8 mrad. Measured: r = 0.984
    with the direct answer 16 % above the windowed one (DESIGN §3.13).
    """
    inner, outer = twin.detector_geometry("BF-S").angles_at(twin.get_camera_length())
    pixel_y, pixel_x = series.frames[0].metadata.extra["angular_pixel_rad"]
    yy, xx = np.mgrid[0:128, 0:128]
    radius = np.hypot((yy - 64 + 0.5) * pixel_y, (xx - 64 + 0.5) * pixel_x)
    disc = (radius >= inner) & (radius < outer)
    electrons = 30e-12 / _ELECTRON_CHARGE_C * _DWELL_S
    gain = series.frames[0].metadata.extra["camera_response"]["gain_counts_per_e"]
    disc_sum = np.array(
        [float(f.data[disc].sum()) for f in series.frames], dtype=np.float64
    ).reshape(16, 16) / (electrons * gain)
    bf = twin.render_ideal(ScanSettings(size_px=16, dwell_time_s=_DWELL_S), detector="BF-S")
    assert float(np.corrcoef(disc_sum.ravel(), bf.ravel())[0, 1]) > 0.95
    assert 0.85 < float(disc_sum.mean() / bf.mean()) < 1.35


def test_the_memory_bound_refuses_collecting_not_streaming_and_before_the_first_position() -> None:
    """A 256 x 256 EMPAD scan is a stream the twin will deliver row by row; HOLDING it is
    what the bound refuses — with the numbers, before a
    single multislice, and with the clock and the ledger where they were."""
    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    before = twin.twin_time_s
    stream = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=256, dwell_time_s=1e-5))
    assert stream.scan_shape == (256, 256) and stream.positions == 65536
    with pytest.raises(AdapterError) as caught:
        stream.collect()
    message = str(caught.value)
    assert "4096 MiB" in message and "512 MiB" in message and "max_4d_bytes" in message
    assert "EMPAD" in message and "256x256" in message
    assert twin.twin_time_s == before  # refused before anything was spent
    assert twin.dose_ledger()["scans"] == 0
    stream.close()  # a stream nobody took: closing it runs no row and charges nothing
    assert twin.dose_ledger()["scans"] == 0
    roomy = TwinMicroscope(_wave_config(max_4d_bytes=8 * 1024 * 1024))  # 64 float32 patterns
    roomy.set_field_of_view(1e-9)
    small = roomy.acquire_4d(FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-5)).collect()
    assert len(small) == 64 and small.complete and small.positions == 64


def test_a_region_scans_only_its_own_positions(twin: TwinMicroscope) -> None:
    region = twin.acquire_4d(
        FourDSettings(
            camera="EMPAD",
            size_px=16,
            dwell_time_s=1e-5,
            region=ScanRegion(left=0.0, top=0.0, width=0.5, height=0.25),
        )
    ).collect()
    assert region.scan_shape == (4, 8) and len(region) == 32
    assert region.frames[-1].metadata.extra["scan_index"] == (3, 7)
    assert region.frames[0].metadata.extra["region"] == {
        "left": 0.0,
        "top": 0.0,
        "width": 0.5,
        "height": 0.25,
    }
    assert (
        region.frames[0].metadata.extra["region"] is not region.frames[1].metadata.extra["region"]
    )


def test_a_blanked_scan_is_dark_frames_and_not_one_multislice() -> None:
    """No beam, no patterns — at the baseline a blanked exposure reads.

    A camera's dark frame is not zero, and a blanked 4D scan must read the
    same level a blanked exposure and a blanked STEM frame do, so a dark set
    is a dark set on every acquisition path.
    """
    # Noisy on purpose: a blanked scan must not jitter positions it never
    # visited, nor ask the noise stage to draw scan noise for them.
    twin = TwinMicroscope(
        _wave_config(
            noise=TwinNoiseConfig(scan_noise_rms_m=2e-11, drift_velocity_m_per_s=(1e-9, 0.0))
        )
    )
    twin.set_field_of_view(1e-9)
    twin.blank_beam()
    result = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-3)).collect()
    assert len(result) == 64
    counts = np.array([f.data for f in result.frames], dtype=np.float64)
    gain = result.frames[0].metadata.extra["camera_response"]["gain_counts_per_e"]
    assert counts.mean() == pytest.approx(1.0 * gain, rel=0.02)  # the twin's dark level, in ADU
    assert all(f.metadata.is_beam_blanked for f in result.frames)
    rows = np.array(
        [f.metadata.extra["scan_position_m"] for f in result.frames], dtype=np.float64
    ).reshape(8, 8, 2)
    assert rows[:, 0, 0] == pytest.approx(rows[0, 0, 0])  # un-jittered, un-drifted


def test_the_clock_advances_by_the_positions_and_the_overhead() -> None:
    twin = TwinMicroscope(_wave_config(clock=TwinClockConfig(acquire_overhead_s=0.4)))
    twin.set_field_of_view(1e-9)
    before = twin.twin_time_s
    result = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-3)).collect()
    assert result.frames[0].metadata.extra["twin_time_s"] == pytest.approx(before)
    assert twin.twin_time_s == pytest.approx(before + 64 * 1e-3 + 0.4)


def test_drift_walks_the_probe_positions_row_by_row() -> None:
    """The positions are the twin's to move, so drift lands on them directly: in the truth. The
    frames say the raster as commanded, as the column's scan generator knows it (DESIGN §3.42)."""
    px = 1e-9 / 8
    row_time = 8 * 1e-4
    vx = px / row_time  # exactly one scan pixel of drift per row
    twin = TwinMicroscope(_wave_config(noise=TwinNoiseConfig(drift_velocity_m_per_s=(vx, 0.0))))
    twin.set_field_of_view(1e-9)
    result = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-4)).collect()
    commanded = np.array(
        [f.metadata.extra["scan_position_m"] for f in result.frames], dtype=np.float64
    ).reshape(8, 8, 2)
    assert commanded[:, 0, 0] == pytest.approx(commanded[0, 0, 0])  # no drift on the record
    assert commanded[0, 1, 0] - commanded[0, 0, 0] == pytest.approx(px, rel=1e-6)
    positions = np.array(
        [twin.frame_truth(f)["scan_position_m"] for f in result.frames], dtype=np.float64
    ).reshape(8, 8, 2)
    # Row r is scanned r * row_time later, so the sample has moved r pixels
    # and the probe lands r pixels EARLIER on it.
    assert positions[1, 0, 0] - positions[0, 0, 0] == pytest.approx(-px, rel=1e-6)
    assert positions[7, 0, 0] - positions[0, 0, 0] == pytest.approx(-7 * px, rel=1e-6)
    assert positions[0, :, 1] == pytest.approx(positions[0, 0, 1])  # y is untouched

    # And a tilted stage does not shrink the drift. The raster foreshortens
    # by 1/cos on the specimen, but the sample's displacement is a world-axis
    # quantity: it is projected WITH the raster, so the position on the
    # record still walks one whole scan pixel per row.
    twin.move_stage(StagePosition(alpha=0.5, beta=0.4))
    tilted = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-4)).collect()
    walked = np.array(
        [twin.frame_truth(f)["scan_position_m"] for f in tilted.frames], dtype=np.float64
    ).reshape(8, 8, 2)
    assert walked[1, 0, 0] - walked[0, 0, 0] == pytest.approx(-px, rel=1e-6)
    assert walked[0, 1, 0] - walked[0, 0, 0] == pytest.approx(px, rel=1e-6)  # pitch is world too


def test_the_series_streams_through_the_datastore_and_reads_back_as_p_ky_kx(
    series, tmp_path: Path
) -> None:
    store = DataStore(tmp_path)
    with store.open_series(
        "fourd", attrs={"scan_shape": "16x16", "plane": "diffraction"}
    ) as writer:
        key = writer.key
        for frame in series.frames:
            writer.append(frame)
    assert store.describe_series(key).count == 256
    assert store.read_array(key).shape == (256, 128, 128)
    assert store.read_array(key, np.s_[3, :4, :4]).shape == (4, 4)  # a chunk, not the set
    assert store.file_attrs(key)["scan_shape"] == "16x16"
    assert store.file_attrs(key)["plane"] == "diffraction"
    (one,) = store.read_frames(key, 17)
    assert one.metadata.extra["scan_index"] == [1, 1]  # JSON round trip: a list


def test_a_4d_scan_is_dose_the_sample_remembers() -> None:
    """A 4D scan is a scan: the same beam over the same rectangle for the same dwell.

    Whatever is read out at the other end, the specimen saw a raster — so it
    joins the ledger exactly as ``acquire_stem_frames``'s does, and a blanked
    one deposits nothing.
    """
    twin = TwinMicroscope(_wave_config(dose_from_imaging=True))
    twin.set_field_of_view(1e-9)
    before = twin.dose_ledger()["scans"]
    twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5)).collect()
    assert twin.dose_ledger()["scans"] == before + 1
    twin.blank_beam()
    twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5)).collect()
    assert twin.dose_ledger()["scans"] == before + 1  # no beam, no dose


def test_a_band_refusal_costs_the_twin_nothing() -> None:
    """An out-of-band camera is refused like an over-budget one: for free.

    ``WaveRenderer.diffraction`` validates at the call, so the twin builds
    its generator BEFORE it advances the clock or asks the noise stage for a
    row of offsets. A refusal therefore leaves the virtual clock where it was
    and the seeded stream exactly where a twin that had never been asked
    would have it — which is what makes a refused call safe to retry.
    """
    too_wide = CameraGeometry(
        name="TooWide", shape=(64, 64), max_angle_rad=0.3, reference_camera_length_m=0.140
    )

    def _built() -> TwinMicroscope:
        scope = TwinMicroscope(
            _wave_config(
                cameras=(*ACEM_CAMERAS, too_wide),
                # Scan noise draws from the seeded stream, which is the half
                # of "costs nothing" a clock assertion cannot see.
                noise=TwinNoiseConfig(scan_noise_rms_m=1e-12),
                dose_from_imaging=True,
            )
        )
        scope.set_field_of_view(1e-9)
        return scope

    refused, untouched = _built(), _built()
    before = refused.twin_time_s
    with pytest.raises(AdapterError, match="band"):
        refused.acquire_4d(FourDSettings(camera="TooWide", size_px=4, dwell_time_s=1e-5)).collect()
    assert refused.twin_time_s == before
    assert refused.dose_ledger()["scans"] == 0

    settings = FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5)
    after, never = refused.acquire_4d(settings).collect(), untouched.acquire_4d(settings).collect()
    for one, other in zip(after.frames, never.frames, strict=True):
        # Same clock, same jitter, same Poisson draw: the refusal did not happen.
        assert one.metadata.extra["twin_time_s"] == other.metadata.extra["twin_time_s"]
        assert one.metadata.extra["scan_position_m"] == other.metadata.extra["scan_position_m"]
        assert np.array_equal(one.data, other.data)


def test_the_abc_the_hybrid_and_the_proxy_all_answer_for_4d() -> None:
    settings = FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5)

    class _Bare(TwinMicroscope):
        def acquire_4d(self, s: FourDSettings):
            return Microscope.acquire_4d(self, s)

    bare = _Bare(_wave_config())
    with pytest.raises(NotSupportedError, match="4D"):
        bare.acquire_4d(settings).collect()

    analytic = TwinMicroscope(TwinBackendConfig(seed=1))
    with pytest.raises(NotSupportedError, match="analytic"):
        analytic.acquire_4d(settings).collect()

    wave = TwinMicroscope(_wave_config())
    wave.set_field_of_view(1e-9)
    proxy = ModeLockedMicroscope(wave)
    assert len(proxy.acquire_4d(settings).collect()) == 16

    hybrid = HybridTwinMicroscope(
        HybridBackendConfig(host="fakes"), inner=TwinMicroscope(TwinBackendConfig()), twin=wave
    )
    try:
        result = hybrid.acquire_4d(settings).collect()
        assert len(result) == 16
        assert result.frames[0].metadata.extra["source"] == "hybrid"
    finally:
        hybrid.close()


def _plan_stack(tmp_path: Path, twin: TwinMicroscope) -> tuple[RecipeContext, DataStore, list[str]]:
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    keys: list[str] = []
    ctx = RecipeContext(
        microscope=twin, datastore=store, events=bus, data_keys=keys, recipe_name="test"
    )
    return ctx, store, keys


def test_a_plan_yields_a_diffraction_exposure_and_is_sent_the_frame(tmp_path: Path) -> None:
    from autoacem.instrument.types import DiffractionSettings
    from autoacem.plans import AcquireDiffraction, PlanDriver

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, _keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx)

    def plan():
        frame = yield AcquireDiffraction(
            settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4), purpose="witness"
        )
        return frame

    frame = driver.drive(plan())
    assert frame.data.shape == (128, 128)
    assert frame.metadata.extra["plane"] == "diffraction"
    entry = driver.trace[-1]
    assert entry["kind"] == "AcquireDiffraction"
    assert entry["camera"] == "EMPAD" and entry["purpose"] == "witness"


def test_a_plan_yielding_acquire_4d_gets_the_set_and_the_run_gets_the_key(
    tmp_path: Path,
) -> None:
    from autoacem.plans import Acquire4D, PlanDriver

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, store, keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx)

    def plan():
        return (
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5))
        )

    result = driver.drive(plan())
    assert len(result) == 16 and result.scan_shape == (4, 4)
    assert result.key is not None and result.key in keys  # the run owns what it wrote
    assert store.describe_series(result.key).count == 16
    assert store.read_array(result.key).shape == (16, 128, 128)
    assert store.file_attrs(result.key)["scan_shape"] == "4x4"
    assert store.file_attrs(result.key)["camera"] == "EMPAD"
    assert driver.trace[-1]["kind"] == "Acquire4D"
    assert driver.trace[-1]["key"] == result.key


def test_both_intents_spend_the_acquisition_budget(tmp_path: Path) -> None:
    from autoacem.instrument.types import DiffractionSettings
    from autoacem.plans import Acquire4D, AcquireDiffraction, PlanDriver
    from autoacem.plans.driver import AcquisitionBudgetExceeded

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, _keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx, acquisition_budget=2)

    def plan():
        yield AcquireDiffraction(settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-5))
        yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
        yield AcquireDiffraction(settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-5))

    with pytest.raises(AcquisitionBudgetExceeded, match="refusing AcquireDiffraction"):
        driver.drive(plan())


def test_a_dry_run_previews_both_without_touching_the_column(tmp_path: Path) -> None:
    from autoacem.instrument.types import DiffractionSettings
    from autoacem.plans import Acquire4D, AcquireDiffraction, PlanDriver

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx, dry_run=True)
    before = twin.twin_time_s

    def plan():
        frame = yield AcquireDiffraction(
            settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4)
        )
        series = yield Acquire4D(
            settings=FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-5)
        )
        return frame, series

    frame, series = driver.drive(plan())
    assert frame.metadata.extra["dry_run"] is True
    assert frame.metadata.detector == "EMPAD"
    assert len(series) == 0 and series.scan_shape == (8, 8)
    assert series.key is not None and series.key.startswith("dry-run-")
    assert twin.twin_time_s == before  # nothing was acquired, so no time was spent
    assert keys == []


def test_the_audit_projections_are_json_safe() -> None:
    import json

    from autoacem.instrument.types import DiffractionSettings
    from autoacem.plans import Acquire4D, AcquireDiffraction

    one = AcquireDiffraction(settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    many = Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-5))
    assert json.loads(json.dumps(one.audit()))["kind"] == "AcquireDiffraction"
    assert json.loads(json.dumps(many.audit()))["size_px"] == 8


def test_a_driven_scan_is_never_held_so_the_memory_bound_does_not_touch_it(tmp_path: Path) -> None:
    """The driver streams rows to disk; ``max_4d_bytes`` bounds ``collect()``, not a run.

    A 64 KiB budget could not hold a single EMPAD pattern, and a 4 x 4 scan
    still goes through the driver whole — that is what the stream is for.
    """
    from autoacem.plans import Acquire4D, PlanDriver

    twin = TwinMicroscope(_wave_config(max_4d_bytes=64 * 1024))
    twin.set_field_of_view(1e-9)
    ctx, store, keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx)

    def plan():
        return (
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5))
        )

    result = driver.drive(plan())
    assert result.complete and result.positions == 16 and len(result) == 16
    assert keys == [result.key] and store.describe_series(result.key).count == 16
    # ... while holding the same set in memory is refused with the numbers.
    with pytest.raises(AdapterError, match="max_4d_bytes"):
        twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5)).collect()


def test_a_refused_4d_set_reaches_the_plan_as_the_adapters_own_sentence(tmp_path: Path) -> None:
    """The adapter refuses first, so the run keeps no key to a set nobody wrote.

    Every refusal fires at the call, before a row exists, and the store is the
    driver's, which is why the order matters: opening the series before the
    acquisition would leave every refusal holding an empty archival file and a
    key on the run's provenance pointing at it. A camera outside the wave
    renderer's band is the refusal exercised here.
    """
    from autoacem.plans import Acquire4D, PlanDriver

    too_wide = CameraGeometry(
        name="TooWide", shape=(64, 64), max_angle_rad=0.3, reference_camera_length_m=0.140
    )
    twin = TwinMicroscope(_wave_config(cameras=(*ACEM_CAMERAS, too_wide)))
    twin.set_field_of_view(1e-9)
    ctx, store, keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx)

    def plan():
        try:
            yield Acquire4D(settings=FourDSettings(camera="TooWide", size_px=4, dwell_time_s=1e-5))
        except AdapterError as exc:
            return str(exc)
        return ""

    message = driver.drive(plan())
    assert "band" in message and "300 mrad" in message  # the twin's sentence, not a traceback
    assert keys == [] and store.list_keys() == []
    assert "key" not in driver.trace[-1]


def test_the_outline_counts_every_acquisition_kind(tmp_path: Path) -> None:
    """A preview that saw only ``Acquire`` reported a diffraction plan as idle.

    The outline is what the console shows before anyone opens the beam, so a
    plan of three exposures previewing as "exactly 0 acquisitions" is worse
    than no preview: it is a confident wrong number.
    """
    from autoacem.instrument.types import DiffractionSettings
    from autoacem.plans import Acquire, Acquire4D, AcquireDiffraction, PlanDriver

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, keys = _plan_stack(tmp_path, twin)

    def plan():
        yield Acquire(settings=ScanSettings(size_px=16, dwell_time_s=1e-6), detectors=("HAADF",))
        yield AcquireDiffraction(settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
        yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5))

    outline = PlanDriver(ctx, dry_run=True).outline(plan())
    assert outline["acquisitions"] == 3
    assert outline["exposure_s"] == pytest.approx(1e-4)  # the stationary exposure, previewed
    assert outline["exact"] is True and outline["truncated"] is False
    assert keys == []  # a preview writes nothing


def test_a_dry_run_spends_the_acquisition_budget_it_previews(tmp_path: Path) -> None:
    """A preview whose budget never bit would call a plan previewable that the
    real run refuses half way through, which is the one thing a preview exists
    to catch."""
    from autoacem.plans import Acquire4D, PlanDriver
    from autoacem.plans.driver import AcquisitionBudgetExceeded

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, _keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx, dry_run=True, acquisition_budget=1)
    before = twin.twin_time_s

    def plan():
        yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
        yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))

    with pytest.raises(AcquisitionBudgetExceeded, match="refusing Acquire4D before imaging"):
        driver.drive(plan())
    assert twin.twin_time_s == before  # refused in a preview, so nothing was spent


def test_a_stationary_exposure_spends_the_exposure_budget(tmp_path: Path) -> None:
    """A probe held still on a camera is dose, and the driver counts it.

    ``Park`` already spends this ledger for exactly the same physics — the
    beam standing on one spot for a stated time — so an exposure that did not
    would let a plan deposit unlimited dose by calling it a Ronchigram.
    """
    from autoacem.instrument.types import DiffractionSettings
    from autoacem.plans import AcquireDiffraction, PlanDriver
    from autoacem.plans.driver import ExposureBudgetExceeded

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, _keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx, exposure_budget_s=2.5e-4)
    after_two: float | None = None

    def plan():
        nonlocal after_two
        for _ in range(2):
            yield AcquireDiffraction(settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
        after_two = twin.twin_time_s
        yield AcquireDiffraction(settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4))

    with pytest.raises(ExposureBudgetExceeded, match="refusing the exposure"):
        driver.drive(plan())
    assert driver.exposed_s == pytest.approx(2e-4)  # two exposures spent, the third refused
    assert twin.twin_time_s == after_two  # refused before the shutter, not after


def test_the_step_observer_sees_a_4d_set_emptied_of_its_frames(tmp_path: Path) -> None:
    """The viewer gets the shape and the key; the pixels are already on disk.

    Handing an observer a deep copy of the whole dataset would cost megabytes
    per step for frames it can read back under the key it is being given.
    """
    from autoacem.plans import Acquire4D, PlanDriver

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, _keys = _plan_stack(tmp_path, twin)
    seen: list[tuple[object, object]] = []
    driver = PlanDriver(ctx, observe_step=lambda msg, reply: seen.append((msg, reply)))

    def plan():
        return (
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
        )

    result = driver.drive(plan())
    _msg, view = seen[-1]
    assert view.frames == () and view.scan_shape == (2, 2)
    assert view.key == result.key  # the key is how a viewer reaches the pixels
    assert len(result) == 4  # the plan itself still holds the whole set


def test_a_set_that_dies_half_way_is_named_in_the_trace_and_flagged_on_disk(
    tmp_path: Path,
) -> None:
    """Two of four positions beats nothing — but only if a reader can find it.

    The counterpart of the refusal above: there the trace carries no key
    because nothing was written, here it carries one from the moment the file
    exists, and the file itself says it never finished.
    """
    from autoacem.plans import Acquire4D, PlanDriver

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, store, keys = _plan_stack(tmp_path, twin)
    opened = ctx.open_series

    class _VolumeFillsUp:
        """A real series that stops accepting frames part way through."""

        def __init__(self, series, after: int) -> None:
            self._series = series
            self._left = after

        @property
        def key(self) -> str:
            return self._series.key

        def append(self, frame, **kwargs):
            if self._left == 0:
                raise DataStoreError("the archive volume filled up mid-set")
            self._left -= 1
            return self._series.append(frame, **kwargs)

        def close(self, *, complete: bool = True) -> None:
            self._series.close(complete=complete)

    ctx.open_series = lambda *args, **kwargs: _VolumeFillsUp(opened(*args, **kwargs), after=2)  # type: ignore[method-assign]
    driver = PlanDriver(ctx)

    def plan():
        try:
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
        except DataStoreError as exc:
            return str(exc)
        return ""

    message = driver.drive(plan())
    assert "filled up mid-set" in message
    key = driver.trace[-1]["key"]
    assert keys == [key]  # the run owns the half set it wrote
    info = store.describe_series(key)
    assert info.count == 2 and info.complete is False


def test_an_engine_run_drives_both_intents_and_banks_no_pattern_by_default(
    tmp_path: Path,
) -> None:
    """End to end: the mode-locked proxy forwards both, the run owns the set.

    A recipe never sees a ``DataStore`` or a ``Microscope`` here — it yields
    two intents and the engine's driver does the rest, which is the whole
    claim the plan protocol makes about the diffraction plane.

    And the set banks NO observation records: one (state, image) pair per set
    is the observation plane's unit, and every pattern of a 4D set shares one
    state, so ``Acquire4D.observe`` is False by default. The set itself is on
    disk under its own key either way.
    """
    from pydantic import BaseModel

    from autoacem.instrument.types import DiffractionSettings, OpticalMode
    from autoacem.observation import ObservationLog
    from autoacem.observation.log import iter_observations
    from autoacem.plans import Acquire4D, AcquireDiffraction

    class _NoParams(BaseModel):
        pass

    class _DiffractionProbe(Recipe):
        name = "diffraction_probe"
        optical_mode = OpticalMode.STEM
        Params = _NoParams

        def plan(self, params):
            frame = yield AcquireDiffraction(
                settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4), purpose="witness"
            )
            series = yield Acquire4D(
                settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5),
                purpose="survey",
            )
            return {"pattern": list(frame.data.shape), "key": series.key}

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    store = DataStore(tmp_path / "data")
    log = ObservationLog(tmp_path / "obs")
    result = Engine(twin, store, EventBus(), observation_log=log).run(_DiffractionProbe())

    assert result.succeeded
    assert result.summary["pattern"] == [128, 128]
    key = result.summary["key"]
    assert result.data_keys == [key]
    info = store.describe_series(key)
    assert info.count == 4 and info.complete is True
    assert store.file_attrs(key)["scan_shape"] == "2x2"
    assert [r for r in iter_observations(tmp_path / "obs") if r.frame.key == key] == []


def test_a_recipe_that_wants_a_record_per_pattern_asks_for_one(tmp_path: Path) -> None:
    """``observe=True`` is the opt-in the default turns off, and it still works."""
    from pydantic import BaseModel

    from autoacem.instrument.types import OpticalMode
    from autoacem.observation import ObservationLog
    from autoacem.observation.log import iter_observations
    from autoacem.plans import Acquire4D

    class _NoParams(BaseModel):
        pass

    class _ObservedSet(Recipe):
        name = "observed_set"
        optical_mode = OpticalMode.STEM
        Params = _NoParams

        def plan(self, params):
            series = yield Acquire4D(
                settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5),
                purpose="survey",
                observe=True,
            )
            return {"key": series.key}

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    store = DataStore(tmp_path / "data")
    log = ObservationLog(tmp_path / "obs")
    result = Engine(twin, store, EventBus(), observation_log=log).run(_ObservedSet())

    assert result.succeeded
    key = result.summary["key"]
    banked = [r for r in iter_observations(tmp_path / "obs") if r.frame.key == key]
    assert len(banked) == 4  # asked for, so every pattern is a (state, image) pair
    assert {r.source.purpose for r in banked} == {"survey"}


def test_an_exposure_at_a_position_goes_through_the_runs_reach(tmp_path: Path) -> None:
    """A ``position`` deflects the probe and rests it there — so it is a park.

    ``AcquireDiffraction`` used to step around the envelope entirely: the
    settings' position was bounded only by the adapter's own deflector limit
    and the exposure only by a field validator, so a pattern could point the
    probe anywhere on the grid and hold it there for a minute inside a run
    whose ``Reach`` said neither. Now it resolves through the same
    ``_beam_target`` a ``Park`` and a ``Shift`` do, before the deflectors move.
    """
    from autoacem.errors import SafetyError
    from autoacem.instrument.types import BeamShift, DiffractionSettings
    from autoacem.plans import AcquireDiffraction, PlanDriver, Reach

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, _keys = _plan_stack(tmp_path, twin)

    def _at(position: BeamShift, exposure_s: float, reach: Reach):
        def plan():
            return (
                yield AcquireDiffraction(
                    settings=DiffractionSettings(
                        camera="EMPAD", exposure_s=exposure_s, position=position
                    ),
                    reach=reach,
                )
            )

        return plan()

    frame = PlanDriver(ctx).drive(
        _at(BeamShift(x=1e-9, y=0.0), 1e-4, Reach(max_radius_m=1e-8, max_dwell_s=1.0))
    )
    assert frame.data.shape == (128, 128)
    assert twin.dose_ledger()["points"] == 1  # in the envelope, so it happened

    spent, dosed = twin.twin_time_s, twin.dose_ledger()
    with pytest.raises(SafetyError, match="beyond the .* reach"):
        PlanDriver(ctx).drive(
            _at(BeamShift(x=1e-8, y=0.0), 1e-4, Reach(max_radius_m=1e-9, reason="the frame"))
        )
    with pytest.raises(SafetyError, match="per-park limit"):
        PlanDriver(ctx).drive(_at(BeamShift(x=1e-9, y=0.0), 2.0, Reach(max_dwell_s=1e-3)))
    # Both refused before the deflectors moved: no beam time, no dose.
    assert twin.twin_time_s == spent and twin.dose_ledger() == dosed


def test_an_exposure_without_a_position_asks_nothing_of_the_envelope(tmp_path: Path) -> None:
    """It deflects nothing — it exposes wherever the probe already is."""
    from autoacem.instrument.types import DiffractionSettings
    from autoacem.plans import AcquireDiffraction, PlanDriver, Reach

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, _store, _keys = _plan_stack(tmp_path, twin)

    def plan():
        return (
            yield AcquireDiffraction(
                settings=DiffractionSettings(camera="EMPAD", exposure_s=2.0),
                reach=Reach(max_radius_m=0.0, max_dwell_s=1e-6),
            )
        )

    assert PlanDriver(ctx).drive(plan()).data.shape == (128, 128)


def test_the_reach_rides_in_the_audit_projection() -> None:
    import json

    from autoacem.instrument.types import DiffractionSettings
    from autoacem.plans import AcquireDiffraction, Reach

    msg = AcquireDiffraction(
        settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4),
        reach=Reach(max_radius_m=5e-9, max_dwell_s=0.5),
    )
    audited = json.loads(json.dumps(msg.audit()))
    assert audited["reach"] == {"max_radius_m": 5e-9, "max_dwell_s": 0.5}
    bare = AcquireDiffraction(settings=DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    assert json.loads(json.dumps(bare.audit()))["reach"] is None


def test_a_4d_scan_is_a_stream_of_rows_taken_once(twin: TwinMicroscope) -> None:
    """The adapter hands out one scan row at a time, and never the same scan twice."""
    stream = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5))
    assert stream.scan_shape == (4, 4) and stream.pattern_shape == (128, 128)
    assert stream.camera == "EMPAD" and stream.positions == 16
    record = stream.record
    assert record["dwell_time_s"] == 1e-5 and record["probe_current_a"] == pytest.approx(30e-12)
    assert record["electrons_per_pattern"] == pytest.approx(30e-12 / _ELECTRON_CHARGE_C * 1e-5)
    max_angle = 0.1081 * 0.270 / twin.get_camera_length()  # the EMPAD row, at this camera length
    assert record["max_angle_rad"] == pytest.approx(max_angle)
    assert record["angular_pixel_rad"][1] == pytest.approx(2 * max_angle / 128)
    rows = list(stream.rows())
    assert [index for index, _ in rows] == [0, 1, 2, 3]
    assert all(len(frames) == 4 for _, frames in rows)
    assert rows[2][1][1].metadata.extra["scan_index"] == (2, 1)
    assert rows[2][1][1].data.dtype == np.float32
    with pytest.raises(RuntimeError, match="one pass"):
        stream.rows()
    with pytest.raises(RuntimeError, match="one pass"):
        stream.collect()


def test_closing_a_stream_early_charges_the_rows_it_swept_and_moves_the_clock_by_them() -> None:
    """Two rows of eight taken, then closed: two rows of dwell on the clock, two rows of
    dose on the ledger — and a film grown by exactly that, not by the scan that was asked."""
    twin = TwinMicroscope(
        _wave_config(dose_from_imaging=True, clock=TwinClockConfig(acquire_overhead_s=0.4))
    )
    twin.set_field_of_view(1e-9)
    before = twin.twin_time_s
    stream = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-3))
    taken = stream.rows()
    first = next(taken)
    second = next(taken)
    assert (first[0], second[0]) == (0, 1) and len(second[1]) == 8
    stream.close()
    with pytest.raises(StopIteration):
        next(taken)
    assert twin.twin_time_s == pytest.approx(before + 0.4 + 2 * 8 * 1e-3)
    assert twin.dose_ledger()["scans"] == 1
    x0, y0, x1, y1, density = twin._dose_rects[-1]
    px = 1e-9 / 8
    assert y1 - y0 == pytest.approx(2 * px) and x1 - x0 == pytest.approx(8 * px)
    assert density == pytest.approx(1e-3 / px**2)
    # The whole scan, for comparison, is the whole field.
    whole = TwinMicroscope(_wave_config(dose_from_imaging=True))
    whole.set_field_of_view(1e-9)
    whole.acquire_4d(FourDSettings(camera="EMPAD", size_px=8, dwell_time_s=1e-3)).collect()
    wx0, wy0, wx1, wy1, _ = whole._dose_rects[-1]
    assert wy1 - wy0 == pytest.approx(8 * px) and wx1 - wx0 == pytest.approx(x1 - x0)


def test_the_driver_streams_rows_reports_each_and_honours_a_stop_between_rows(
    tmp_path: Path,
) -> None:
    """The set goes to disk row by row; a stop lands between rows and keeps what landed."""
    from threading import Event

    from autoacem.plans import Acquire4D, PlanDriver
    from autoacem.plans.messages import Stopped

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, store, keys = _plan_stack(tmp_path, twin)
    stop = Event()
    reported: list[tuple[int, int]] = []

    def progress(payload: dict) -> None:
        if "row" in payload:
            reported.append((payload["row"], payload["rows"]))
            if payload["row"] == 2:
                stop.set()

    driver = PlanDriver(ctx, stop=stop, progress=progress)
    got: dict[str, object] = {}

    def plan():
        try:
            got["series"] = yield Acquire4D(
                settings=FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5)
            )
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5))
        except Stopped as exc:
            got["stopped"] = str(exc)
        return "cleaned up"

    assert driver.drive(plan()) == "cleaned up"
    series = got["series"]
    assert series.complete is False and series.positions == 8 and len(series) == 8
    assert series.frames == ()  # the pixels are on disk, not in the plan
    assert "Acquire4D" in str(got["stopped"])  # the stop itself landed before the next message
    assert reported == [(1, 4), (2, 4)]
    info = store.describe_series(series.key)
    assert info.count == 8 and info.complete is False
    assert keys == [series.key]
    assert driver.trace[0]["stopped_after_rows"] == 2 and driver.trace[0]["rows"] == 2
    # The twin charged and clocked only the two rows the driver took.
    assert twin.twin_time_s == pytest.approx(2 * 4 * 1e-5)


def test_the_series_carries_the_streams_record_in_its_attributes(tmp_path: Path) -> None:
    """What the frames cannot carry between them — the set's own facts — sits on the file."""
    from autoacem.plans import Acquire4D, PlanDriver

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(1e-9)
    ctx, store, _keys = _plan_stack(tmp_path, twin)
    driver = PlanDriver(ctx)

    def plan():
        return (
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
        )

    result = driver.drive(plan())
    assert result.complete and result.positions == 4 and len(result) == 4
    attrs = store.file_attrs(result.key)
    assert attrs["scan_shape"] == "2x2" and attrs["plane"] == "diffraction"
    assert attrs["camera"] == "EMPAD" and attrs["pattern_shape"] == "[128, 128]"
    assert float(attrs["probe_current_a"]) == pytest.approx(30e-12)
    assert float(attrs["dwell_time_s"]) == pytest.approx(1e-5)
    assert float(attrs["electrons_per_pattern"]) == pytest.approx(
        30e-12 / _ELECTRON_CHARGE_C * 1e-5
    )
    assert float(attrs["scan_pixel_size_m"]) == pytest.approx(1e-9 / 2)
    assert float(attrs["max_angle_rad"]) == pytest.approx(0.1081 * 0.270 / twin.get_camera_length())
    info = store.describe_series(result.key)
    assert info.count == 4 and info.complete is True and info.dtype == "float32"
