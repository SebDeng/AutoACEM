"""Helpers for tests on the trial's twin (``configs/twin-trial.yaml``, DESIGN §3.35).

They move the twin by its own truth, as no operator can: a test of what a frame shows should
not also have to find the place, the height and the zone by frames. Every move ends upward, so
each drive's play is taken up and the specimen is where the read-back says.
"""

from __future__ import annotations

import math
from pathlib import Path

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_weather import still
from autoacem.config import SiteConfig, create_microscope, load_config
from autoacem.instrument.types import StagePosition

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"
UM = 1e-6
DEG = math.pi / 180.0

#: A corrector state as a tune leaves it: the low orders near zero, and the high orders at the
#: mean of its checks (probetune's reload scenario, ``[tuned]``).
TUNED: dict[str, tuple[float, float]] = {
    "C1": (0.0, 0.0),
    "A1": (0.2e-9, 0.1e-9),
    "B2": (4e-9, -3e-9),
    "A2": (20e-9, 10e-9),
    "C3": (-0.956e-6, 0.0),
    "S3": (-0.314e-6, 0.026e-6),
    "A3": (-0.196e-6, -0.011e-6),
    "D4": (-1.356e-6, 1.232e-6),
    "B4": (-1.065e-6, -2.034e-6),
    "A4": (0.662e-6, 0.359e-6),
}


def trial_config(*, weather: bool = False) -> SiteConfig:
    """The trial's world: held still unless ``weather`` (it carries the column's weather by
    default, DESIGN §3.36; a test of one picture pins it still)."""
    config = load_config(TRIAL)
    return config if weather else still(config)


def trial_twin(*, weather: bool = False) -> TwinMicroscope:
    mic = create_microscope(trial_config(weather=weather))
    assert isinstance(mic, TwinMicroscope)
    return mic


def mid(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def centre(mic: TwinMicroscope, x: float, y: float) -> None:
    """Bring a place on the specimen under the probe, at the eucentric height."""
    for _ in range(4):
        here, drive = mic.stage_pose(), mic.get_stage()
        tx = drive.x + (x - here.x_m) * math.cos(here.beta_rad)
        ty = drive.y + (y - here.y_m)
        mic.move_stage(StagePosition(x=tx - 3 * UM, y=ty - 3 * UM))
        mic.move_stage(StagePosition(x=tx, y=ty))
        z = mic.eucentric_z()
        mic.move_stage(StagePosition(z=z - 3 * UM))
        mic.move_stage(StagePosition(z=z))


def tilt(mic: TwinMicroscope, alpha_deg: float, beta_deg: float) -> None:
    """Both tilts, beta from below, then the place and the height found again: a tilt on this
    stage moves both (zonewalk does the same after each step)."""
    here = mic.stage_pose()
    mic.move_stage(StagePosition(alpha=alpha_deg * DEG, beta=(beta_deg - 2.0) * DEG))
    mic.move_stage(StagePosition(beta=beta_deg * DEG))
    centre(mic, here.x_m, here.y_m)


def to_zone(mic: TwinMicroscope, off_deg: tuple[float, float] = (0.0, 0.0)) -> None:
    """Tilt until the crystal under the probe is ``off_deg`` from its zone."""
    for _ in range(3):
        off, stage = mic.zone_truth(), mic.get_stage()
        assert off is not None, "the probe is not on crystal"
        tilt(mic, stage.alpha / DEG - off[0] + off_deg[0], stage.beta / DEG - off[1] + off_deg[1])
