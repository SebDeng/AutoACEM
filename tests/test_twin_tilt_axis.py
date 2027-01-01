"""A stage tilt turns the specimen about the beam, not about the stage's origin.

The goniometer's tilt axis passes through the optical axis, so the specimen
point on it — the stage position — stays where it is under a tilt and only the
distance from it foreshortens. Dividing the whole stage coordinate by
cos would scale about the stage's origin: a field 8 um out would move 104 nm
between the 0 and 10 degree frames of a tilt series, and one 64 um out ~1 um.
These pin the paths that share the one helper, ``twin_raster.specimen_coordinates``:
the STEM rasters, the finite film's field check, the TEM camera, and the places
the dose account books. The probe and the 4D raster are pinned in
``test_diffraction.py``, the goniometer's stage in ``test_twin_stage.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters import wave_renderer
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_raster import specimen_coordinates
from autoacem.analysis.drift import estimate_shift
from autoacem.config import GoldFilmSpec, TransferGridSpec, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import (
    BeamShift,
    CameraSettings,
    OpticalMode,
    ScanSettings,
    StagePosition,
)
from autoacem.recipes.engine import Engine
from autoacem.recipes.tilt_series import TiltSeries
from autoacem_optics.gold_film import GoldFilm

ALPHA, BETA = 0.4, 0.3


def test_an_untilted_axis_keeps_its_world_coordinate_bit_for_bit() -> None:
    """Every untilted golden route rides on this: the fix may not move them by a last bit."""
    xs = np.linspace(-3.7e-6, 9.1e-6, 101)
    ys = np.linspace(2.3e-6, -5.9e-6, 77)
    stage = StagePosition(x=6.1e-6, y=-8.3e-6, alpha=0.0, beta=ALPHA)
    out_x, out_y = specimen_coordinates(xs, ys, stage)
    assert np.array_equal(out_y, ys)  # alpha 0: y is the world's
    assert not np.array_equal(out_x, xs)  # beta foreshortens x


def test_the_stage_position_stays_put_and_the_distance_from_it_foreshortens() -> None:
    stage = StagePosition(x=6e-6, y=8e-6, alpha=ALPHA, beta=BETA)
    out_x, out_y = specimen_coordinates(np.array([6e-6, 6.5e-6]), np.array([8e-6, 7e-6]), stage)
    assert out_x == pytest.approx([6e-6, 6e-6 + 0.5e-6 / math.cos(BETA)], abs=1e-18)
    assert out_y == pytest.approx([8e-6, 8e-6 - 1e-6 / math.cos(ALPHA)], abs=1e-18)


def _spy(monkeypatch: pytest.MonkeyPatch, cls: type, name: str) -> list[tuple[np.ndarray, ...]]:
    """Record the coordinate arrays every ``cls.name(self, xs, ys, ...)`` call is handed."""
    seen: list[tuple[np.ndarray, ...]] = []
    real = getattr(cls, name)

    def spy(self: object, xs: np.ndarray, ys: np.ndarray, *args: object, **kwargs: object):
        seen.append((np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)))
        return real(self, xs, ys, *args, **kwargs)

    monkeypatch.setattr(cls, name, spy)
    return seen


def _analytic() -> tuple[TwinMicroscope, float, float, int]:
    return TwinMicroscope(TwinBackendConfig(seed=7)), 1e-6, 6e-6, 1


def _physical() -> tuple[TwinMicroscope, float, float, int]:
    config = TwinBackendConfig(
        sample="au_film", aperture_rad=0.0214, gold_film=GoldFilmSpec(morphology="reference_a")
    )
    return TwinMicroscope(config), 200e-9, 100e-9, config.physical_probe.specimen_supersampling


def _wave() -> tuple[TwinMicroscope, float, float, int]:
    config = TwinBackendConfig(
        physics="wave",
        sample="mos2",
        seed=42,
        supercell=(2, 2),
        rotation_rad=0.0,
        vacancy_fraction=0.0,
        smatrix_interpolation=2,
    )
    return TwinMicroscope(config), 1.5e-9, 2e-9, 1


def _place(
    twin: TwinMicroscope, fov: float, reach: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Off the origin on both axes, tilted on both, a beam shift on both: (stage, shift)."""
    stage, shift = (reach, -0.8 * reach), (0.05 * fov, -0.08 * fov)
    twin.set_defocus(0.0)
    twin.set_field_of_view(fov)
    twin.move_stage(StagePosition(x=stage[0], y=stage[1], alpha=ALPHA, beta=BETA))
    twin.set_beam_shift(BeamShift(x=shift[0], y=shift[1]))
    return stage, shift


@pytest.mark.parametrize(
    "build", [_analytic, _physical, _wave], ids=["analytic", "physical", "wave"]
)
def test_every_raster_renderer_samples_about_the_stage_position(
    monkeypatch: pytest.MonkeyPatch, build
) -> None:
    """The grid a renderer is handed is centred on ``stage + beam_shift / cos``.

    With the stage off the origin on both axes and a beam shift on both, the
    centre says the stage position stayed put (origin scaling would put it at
    ``stage / cos``) and that the shift foreshortened; the pitch says the pixels did.
    """
    twin, fov, reach, factor = build()
    cls = wave_renderer.WaveRenderer if twin._wave is not None else type(twin._sample)
    seen = _spy(monkeypatch, cls, "render")
    (sx, sy), (bx, by) = _place(twin, fov, reach)
    size = 16
    twin.render_ideal(ScanSettings(size_px=size, dwell_time_s=1e-6))
    xs, ys = seen[0]
    cos_a, cos_b = math.cos(ALPHA), math.cos(BETA)
    centre = ((xs[0] + xs[-1]) / 2.0, (ys[0] + ys[-1]) / 2.0)
    assert centre[0] == pytest.approx(sx + bx / cos_b, abs=1e-6 * fov)
    assert centre[1] == pytest.approx(sy + by / cos_a, abs=1e-6 * fov)
    pixel = fov / size / factor
    assert xs[1] - xs[0] == pytest.approx(pixel / cos_b, rel=1e-9)
    assert ys[1] - ys[0] == pytest.approx(pixel / cos_a, rel=1e-9)


def test_the_finite_films_field_check_asks_about_the_field_the_scan_will_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reference film is 600 nm across, and a scan is refused before the clock if
    it would leave it. The check must ask about the window the render then samples."""
    seen = _spy(monkeypatch, GoldFilm, "coverage")
    twin, fov, reach, _ = _physical()
    (sx, sy), (bx, by) = _place(twin, fov, reach)
    twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), ["HAADF"])
    bounds_x, bounds_y = next(call for call in seen if call[0].size == 2)
    assert bounds_x.mean() == pytest.approx(sx + bx / math.cos(BETA), abs=1e-15)
    assert bounds_y.mean() == pytest.approx(sy + by / math.cos(ALPHA), abs=1e-15)


def test_the_dose_account_books_a_scan_where_the_scan_sampled() -> None:
    """The account's place is the specimen's, foreshortened as the raster was: a scan's event
    is centred on ``stage + beam_shift / cos``, and only its size is divided by cos."""
    twin, fov, reach, _ = _analytic()
    (sx, sy), (bx, by) = _place(twin, fov, reach)
    twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), ["HAADF"])
    event = twin.dose_account()[-1]
    assert event.kind == "scan"
    assert event.x_m == pytest.approx(sx + bx / math.cos(BETA), abs=1e-15)
    assert event.y_m == pytest.approx(sy + by / math.cos(ALPHA), abs=1e-15)
    assert event.width_m == pytest.approx(fov / math.cos(BETA), rel=1e-12)
    assert event.height_m == pytest.approx(fov / math.cos(ALPHA), rel=1e-12)


def test_the_tem_camera_samples_about_the_stage_position_and_its_contours_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The TEM image's phases and its bend contours read one grid of the specimen's own
    coordinates, centred on the stage position: scaling about the origin would put
    this field's centre at ``stage / cos``."""
    from autoacem.adapters import twin_tem_camera

    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="transfer_grid",
            seed=5,
            ht_v=300e3,
            transfer_grid=TransferGridSpec(flake_count=10, film="holey"),
        )
    )
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    twin.set_magnification("LM 460 x")
    twin.set_beam_diameter(3.42e-3)
    stage = (6e-6, -8e-6)
    twin.move_stage(StagePosition(x=stage[0], y=stage[1], alpha=ALPHA, beta=BETA))
    phases: list[tuple[np.ndarray, np.ndarray]] = []
    contours: list[tuple[np.ndarray, np.ndarray]] = []
    real_maps = twin_tem_camera.tem_maps

    def maps(sample: object, xs: np.ndarray, ys: np.ndarray, **kwargs: object):
        phases.append((np.array(xs), np.array(ys)))
        return real_maps(sample, xs, ys, **kwargs)

    def contrast(xs: np.ndarray, ys: np.ndarray, aperture_rad: float) -> np.ndarray:
        contours.append((np.array(xs), np.array(ys)))
        return np.ones((len(ys), len(xs)))

    monkeypatch.setattr(twin_tem_camera, "tem_maps", maps)
    monkeypatch.setattr(twin._sample, "diffraction_contrast", contrast, raising=False)
    twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5, binning=4))
    (xs, ys), (cx, cy) = phases[-1], contours[-1]
    assert np.array_equal(xs, cx) and np.array_equal(ys, cy)
    assert (xs[0] + xs[-1]) / 2.0 == pytest.approx(stage[0], abs=1e-12)
    assert (ys[0] + ys[-1]) / 2.0 == pytest.approx(stage[1], abs=1e-12)


def test_a_tilt_series_away_from_the_origin_keeps_its_field(tmp_path: Path) -> None:
    """The recipe end to end, 8 um from the stage's origin: 0 to 10 degrees of alpha.

    Scaling about the origin moved the field 104 nm here (13 pixels); a tilt
    about the beam only foreshortens it about the frame's centre, which the
    registration reads as a nanometre or two.
    """
    fov, size = 1e-6, 128
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=500))
    twin.set_field_of_view(fov)
    twin.move_stage(StagePosition(x=6e-6, y=8e-6))
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    result = Engine(twin, store, bus).run(
        TiltSeries(),
        {
            "start_rad": 0.0,
            "end_rad": math.radians(10.0),
            "steps": 2,
            "size_px": size,
            "dwell_time_s": 2e-5,
        },
    )
    assert result.succeeded is True
    flat, tilted = store.get_frames(result.summary["key"])
    assert tilted.metadata.stage.alpha == pytest.approx(math.radians(10.0))
    shift = estimate_shift(
        flat.data.astype(np.float64), tilted.data.astype(np.float64), fov / size, whiten=False
    )
    assert math.hypot(shift.dx_m, shift.dy_m) < 5e-9, (shift.dx_m, shift.dy_m)
