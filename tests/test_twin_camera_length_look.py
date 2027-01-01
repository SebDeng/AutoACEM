"""The camera length on the lamella twin (DESIGN §3.49): the FluCam's look is that much larger or
smaller on the camera, and an annular detector collects other angles. Geometry alone stands
behind both; no look of the column at another camera length does."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters import twin_kikuchi
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import create_microscope, load_config
from autoacem.instrument.types import CameraSettings, ScanSettings, StagePosition

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"
UM = 1e-6
DEG = math.pi / 180.0
LOOK = CameraSettings(camera="Flucam", exposure_s=1.0)

pole = pytest.importorskip("zonewalk.pole")


def _centre(mic: TwinMicroscope, x: float, y: float) -> None:
    """A place on the specimen under the probe at the eucentric height, by the twin's truth."""
    for _ in range(4):
        here, drive = mic.stage_pose(), mic.get_stage()
        tx = drive.x + (x - here.x_m) * math.cos(here.beta_rad)
        ty = drive.y + (y - here.y_m)
        mic.move_stage(StagePosition(x=tx - 3 * UM, y=ty - 3 * UM))
        mic.move_stage(StagePosition(x=tx, y=ty))
        z = mic.eucentric_z()
        mic.move_stage(StagePosition(z=z - 3 * UM))
        mic.move_stage(StagePosition(z=z))


@pytest.fixture
def twin() -> TwinMicroscope:
    """The trial's twin on its window, a few degrees off the zone, the screen in, HAADF out."""
    mic = create_microscope(load_config(TRIAL))
    box = mic._sample.lamella_parts()[0]["window"]
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    _centre(mic, x, y)
    mic.move_stage(StagePosition(alpha=5.5 * DEG, beta=-7.5 * DEG))
    mic.move_stage(StagePosition(beta=-5.5 * DEG))
    _centre(mic, x, y)
    mic.set_screen_inserted(True)
    mic.set_detector_inserted("HAADF", False)
    mic.set_column_valves(True)
    mic.unblank_beam()
    return mic


def _read(mic: TwinMicroscope):
    return pole.read_look(np.asarray(mic.acquire_camera(LOOK).data, dtype=float))


def test_the_pattern_is_as_much_smaller_on_the_camera_as_the_camera_length(twin) -> None:
    own = float(twin._config.camera_length_m)
    radius = twin_kikuchi._disc_now(twin)[0].disc_radius_px
    assert twin_kikuchi._disc_now(twin)[1] == pytest.approx(1.0)
    at_own = _read(twin)
    assert at_own.found, at_own.why

    twin.set_camera_length(0.75 * own)
    config, dose = twin_kikuchi._disc_now(twin)
    assert config.disc_radius_px == pytest.approx(0.75 * radius)
    assert dose == pytest.approx(0.75**-2)
    shorter = _read(twin)
    assert shorter.found, shorter.why
    # The same tilt off the zone, three quarters as far from the disc on the camera.
    assert math.hypot(*shorter.pole_px) == pytest.approx(
        0.75 * math.hypot(*at_own.pole_px), rel=0.12
    )

    twin.set_camera_length(own)
    assert twin_kikuchi._disc_now(twin)[0].disc_radius_px == pytest.approx(radius)


def test_an_annulus_takes_less_from_higher_angles(twin) -> None:
    own = float(twin._config.camera_length_m)
    geometry = twin.detector_geometry("HAADF")
    assert geometry is not None
    here = geometry.angles_at(own)
    assert twin_kikuchi.annulus_factor(twin, here, here) == pytest.approx(1.0)
    # A shorter camera length moves the annulus out, where the crystal scatters less.
    assert twin_kikuchi.annulus_factor(twin, here, geometry.angles_at(0.5 * own)) < 0.7
    assert twin_kikuchi.annulus_factor(twin, here, geometry.angles_at(1.5 * own)) > 1.2


def test_the_haadf_frame_follows_the_camera_length(twin) -> None:
    own = float(twin._config.camera_length_m)
    twin.set_screen_inserted(False)
    twin.set_detector_inserted("HAADF", True)
    twin.set_field_of_view(40e-9)
    scan = ScanSettings(size_px=128, dwell_time_s=2e-6)

    def level() -> float:
        return float(np.asarray(twin.acquire_stem_frames(scan, ["HAADF"])[0].data, float).mean())

    at_own = level()
    twin.set_camera_length(0.5 * own)
    assert level() < 0.8 * at_own
