"""The twin's goniometer (DESIGN §3.35): the rigid body, the drives' play, and what a frame shows.

Three levels. The geometry alone, held to what the column was measured to do. The twin's own
stage, where the read-back and the truth part. And frames: the shift between two alpha tilts
that a height measurement reads, and the focus a Z move changes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters import twin_stage
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_raster import specimen_coordinates
from autoacem.config import TwinBackendConfig, TwinStageConfig
from autoacem.instrument.microscope import OpticalMode
from autoacem.instrument.types import CameraSettings, ScanSettings, StagePosition

UM = 1e-6
DEG = math.pi / 180.0


def _at(**axes: float) -> StagePosition:
    return StagePosition(**{"x": 0.0, "y": 0.0, "z": 0.0, "alpha": 0.0, "beta": 0.0, **axes})


GONIO = TwinStageConfig(kinematics="goniometer")


# -- the geometry ---------------------------------------------------------------------------


def test_at_the_eucentric_height_alpha_moves_nothing() -> None:
    for alpha in (-20 * DEG, 0.0, 12 * DEG):
        here = twin_stage.pose(GONIO, _at(x=40 * UM, y=-30 * UM, alpha=alpha))
        assert (here.x_m, here.y_m) == pytest.approx((40 * UM, -30 * UM), abs=1e-15)
        assert here.height_error_m == 0.0 and here.lab_height_m == 0.0


def test_off_the_height_the_picture_moves_two_dz_sin_a_between_the_tilts() -> None:
    # A specimen dZ off the tilt axis moves about 2 dZ sin(A).
    dz, a = 3.0 * UM, 10 * DEG
    plus = twin_stage.pose(GONIO, _at(z=dz, alpha=a))
    minus = twin_stage.pose(GONIO, _at(z=dz, alpha=-a))
    # The specimen point under the axis moves by dZ tan(A) in the specimen's own plane, which
    # the tilt foreshortens by cos(A) in the picture.
    in_picture = (plus.y_m - minus.y_m) * math.cos(a)
    assert in_picture == pytest.approx(2 * dz * math.sin(a), rel=1e-12)
    assert plus.x_m == minus.x_m == 0.0
    assert plus.lab_height_m == pytest.approx(dz / math.cos(a))


def test_the_specimen_s_own_height_sets_the_eucentric_z() -> None:
    config = GONIO.model_copy(update={"specimen_height_m": -4 * UM, "eucentric_z_m": 20 * UM})
    assert twin_stage.pose(config, _at(z=7 * UM)).height_error_m == pytest.approx(-17 * UM)
    there = twin_stage.pose(config, _at(z=24 * UM, alpha=15 * DEG))
    assert there.height_error_m == pytest.approx(0.0, abs=1e-18)


def test_a_height_map_is_read_where_the_specimen_ends_up() -> None:
    def ramp(x: float, y: float) -> float:
        return 0.01 * y  # 10 nm of height per um of y

    here = twin_stage.pose(GONIO, _at(y=100 * UM, alpha=10 * DEG), ramp)
    # The height at the place under the axis, not at the read-back's place.
    assert here.height_error_m == pytest.approx(0.01 * here.y_m, rel=1e-6)
    assert here.y_m != pytest.approx(100 * UM, abs=1e-9)


def test_beta_changes_the_height_by_the_distance_from_its_axis() -> None:
    # zonewalk's profile, from 12 Z scans: beta's axis at x = 21 um, and a specimen
    # x um from it rises by x tan(beta), so the Z that brings it back is -x tan(beta)
    # (`plans.refind_z`). At x = -251 um that is about 4.7 um a degree.
    config = GONIO.model_copy(update={"beta_axis_x_m": 21 * UM})
    for x in (-251 * UM, 38 * UM):
        for beta in (-3 * DEG, 1 * DEG, 3 * DEG):
            here = twin_stage.pose(config, _at(x=x, beta=beta))
            assert here.height_error_m == pytest.approx((x - 21 * UM) * math.tan(beta), rel=1e-12)
    one_degree = twin_stage.pose(config, _at(x=-251 * UM, beta=1 * DEG)).height_error_m
    assert one_degree == pytest.approx(-4.75 * UM, abs=0.01 * UM)  # down: Z comes up to it
    # On beta's own axis a tilt changes no height.
    assert twin_stage.pose(config, _at(x=21 * UM, beta=3 * DEG)).height_error_m == pytest.approx(0)


def test_with_the_z_scale_the_read_back_that_brings_beta_back_is_still_the_scans() -> None:
    # The 12 beta scans measured the Z read-back that brings a beta step back: -(x - 21 um)
    # tan(beta), whatever the read-back's true scale. With the trial world's 0.79 a twin that
    # kept the read-back's scale here would need 1.27 times that, and zonewalk's scan would miss
    # it on a lamella 600 um out.
    config = GONIO.model_copy(update={"beta_axis_x_m": 21 * UM, "z_scale": 0.79})
    for x in (-251 * UM, 38 * UM, 629 * UM):
        for beta in (-2.8 * DEG, 2.1 * DEG):
            tilted = twin_stage.pose(config, _at(x=x, beta=beta))
            dz = -(x - 21 * UM) * math.tan(beta)
            back = twin_stage.pose(config, _at(x=x, beta=beta, z=dz))
            flat = twin_stage.pose(config, _at(x=x))
            assert back.height_error_m == pytest.approx(flat.height_error_m, abs=1e-12)
            assert tilted.height_error_m != pytest.approx(flat.height_error_m, abs=1e-9)


def test_a_beta_tilt_at_an_alpha_tilt_moves_the_field_sideways() -> None:
    # A column shows about 0.4 um a degree near alpha 5 deg (zonewalk's simulator). It is beta's
    # height change, turned sideways by alpha.
    config = GONIO.model_copy(update={"beta_axis_x_m": 21 * UM})
    before = twin_stage.pose(config, _at(x=-265 * UM, alpha=5 * DEG))
    after = twin_stage.pose(config, _at(x=-265 * UM, alpha=5 * DEG, beta=1 * DEG))
    in_picture = (after.y_m - before.y_m) * math.cos(5 * DEG)
    assert abs(in_picture) == pytest.approx(0.435 * UM, abs=0.005 * UM)


def test_a_z_move_at_a_tilt_shifts_the_field_by_its_sine() -> None:
    a = 7 * DEG
    low = twin_stage.pose(GONIO, _at(alpha=a))
    high = twin_stage.pose(GONIO, _at(alpha=a, z=1 * UM))
    assert (high.y_m - low.y_m) * math.cos(a) == pytest.approx(math.sin(a) * UM, rel=1e-12)


def test_the_z_read_back_has_its_scale_and_the_pivot_its_depth() -> None:
    config = GONIO.model_copy(update={"z_scale": 0.79, "beta_pivot_depth_m": 10 * UM})
    assert twin_stage.pose(config, _at(z=2 * UM)).height_error_m == pytest.approx(1.58 * UM)
    tilted = twin_stage.pose(config, _at(beta=2 * DEG))
    # A pivot below the plane carries the specimen sideways as it turns. The point that comes
    # under the axis is one from the side that rose, by depth * (1 - cos) / cos.
    assert tilted.x_m == pytest.approx(10 * UM * math.tan(2 * DEG), rel=1e-9)
    rise = 10 * UM * (1 - math.cos(2 * DEG)) / math.cos(2 * DEG)
    # What beta does to the height is in read-back units, as the beta scans measured it.
    assert tilted.height_error_m == pytest.approx(0.79 * rise, rel=1e-9)


def test_the_optical_stage_puts_the_point_on_the_axis_of_every_renderer() -> None:
    here = twin_stage.pose(GONIO, _at(x=50 * UM, y=20 * UM, z=2 * UM, alpha=10 * DEG, beta=4 * DEG))
    seen = here.optical_stage(2 * UM)
    # The renderers foreshorten about the stage position: the point stays on
    # the axis, and only an offset from it foreshortens.
    xs, ys = specimen_coordinates(
        np.array([seen.x, seen.x + 1 * UM]), np.array([seen.y, seen.y - 1 * UM]), seen
    )
    assert xs == pytest.approx([here.x_m, here.x_m + 1 * UM / math.cos(4 * DEG)], abs=1e-15)
    assert ys == pytest.approx([here.y_m, here.y_m - 1 * UM / math.cos(10 * DEG)], abs=1e-15)


# -- the drives' play -----------------------------------------------------------------------


def test_a_reversal_moves_nothing_until_the_play_is_taken_up() -> None:
    play = twin_stage.Play(TwinStageConfig(backlash_m=(0.39 * UM, 0.39 * UM, 0.9 * UM)))
    a = _at()
    b = _at(z=2 * UM)
    assert play.follow(a, b).z == pytest.approx(2 * UM)  # up: the specimen comes along
    c = _at(z=1.5 * UM)
    assert play.follow(b, c).z == pytest.approx(2 * UM)  # down 0.5 um: inside the play
    d = _at(z=0.5 * UM)
    assert play.follow(c, d).z == pytest.approx(1.4 * UM)  # past it: 0.9 um behind
    e = _at(z=1.0 * UM)
    assert play.follow(d, e).z == pytest.approx(1.4 * UM)  # up again, and nothing yet
    assert play.follow(e, _at(z=1.6 * UM)).z == pytest.approx(1.6 * UM)


def test_a_short_move_lands_short_and_the_read_back_does_not_say() -> None:
    # zonewalk: moves under 0.3 um land at about 40 %.
    play = twin_stage.Play(TwinStageConfig(short_move_m=0.3 * UM, short_response=0.4))
    assert play.follow(_at(), _at(x=0.2 * UM)).x == pytest.approx(0.08 * UM)
    assert play.follow(_at(x=0.2 * UM), _at(x=1.2 * UM)).x == pytest.approx(1.08 * UM)
    # Z is not an x or y drive: a short Z move is whole.
    assert play.follow(_at(x=1.2 * UM), _at(x=1.2 * UM, z=0.1 * UM)).z == pytest.approx(0.1 * UM)


def test_beta_has_its_own_play() -> None:
    play = twin_stage.Play(TwinStageConfig(beta_backlash_rad=0.3 * DEG))
    up = play.follow(_at(), _at(beta=3 * DEG))
    back = play.follow(_at(beta=3 * DEG), _at(beta=2 * DEG))
    assert up.beta == pytest.approx(3 * DEG) and back.beta == pytest.approx(2.3 * DEG)


def test_the_config_refuses_a_negative_play() -> None:
    with pytest.raises(ValueError, match="backlash_m"):
        TwinStageConfig(backlash_m=(0.0, -1e-7, 0.0))
    assert not TwinStageConfig().has_play
    assert TwinStageConfig(beta_backlash_rad=0.001).has_play


# -- the twin's stage -----------------------------------------------------------------------


def _twin(stage: dict | None = None, **backend) -> TwinMicroscope:
    config = TwinBackendConfig(seed=7, stage=stage or {}, **backend)
    return TwinMicroscope(config, events=None)


def test_the_flat_stage_is_the_read_back_itself() -> None:
    mic = _twin()
    mic.move_stage(StagePosition(x=5 * UM, z=3 * UM, alpha=0.1))
    assert mic._stage is mic._drive  # the very object: nothing that existed moves by a bit
    assert mic.stage_pose() is None and mic.eucentric_z() is None
    assert mic._probe_defocus_m() == mic.get_defocus()


def test_the_read_back_is_what_was_commanded_whatever_the_specimen_did() -> None:
    mic = _twin({"kinematics": "goniometer", "backlash_m": (0.0, 0.0, 0.9 * UM)})
    mic.move_stage(StagePosition(z=2 * UM))
    mic.move_stage(StagePosition(z=-0.5 * UM), relative=True)
    assert mic.get_stage().z == pytest.approx(1.5 * UM)
    assert mic.stage_pose().height_error_m == pytest.approx(2 * UM)
    assert mic.eucentric_z() == pytest.approx(0.0)  # as reached from below
    mic.move_stage(StagePosition(z=-3 * UM))
    mic.move_stage(StagePosition(z=mic.eucentric_z()))
    assert mic.stage_pose().height_error_m == pytest.approx(0.0, abs=1e-15)


def test_a_z_move_carries_y_with_it_and_the_read_back_shows_it() -> None:
    # Measured: +0.033 um of Y per um of Z, the read-back creeping with no Y command.
    mic = _twin({"kinematics": "goniometer", "z_to_y": 0.033})
    mic.move_stage(StagePosition(y=400 * UM))
    mic.move_stage(StagePosition(z=21 * UM))
    assert mic.get_stage().y == pytest.approx(400.69 * UM, abs=0.01 * UM)
    assert mic.stage_pose().y_m == pytest.approx(400.69 * UM, abs=0.01 * UM)
    mic.move_stage(StagePosition(y=400 * UM, z=0.0))  # a y command is a y command
    assert mic.get_stage().y == pytest.approx(400 * UM)


def test_the_height_defocuses_the_probe_one_for_one() -> None:
    mic = _twin({"kinematics": "goniometer", "defocus_scale": 1.37})
    mic.set_defocus(100e-9)
    assert mic._probe_defocus_m() == pytest.approx(137e-9)
    mic.move_stage(StagePosition(z=1 * UM))
    assert mic._probe_defocus_m() == pytest.approx(137e-9 - 1 * UM)
    assert mic.get_defocus() == pytest.approx(100e-9)  # the setting is still the setting


def test_a_snapshot_restores_the_read_back_and_the_specimen_follows() -> None:
    mic = _twin({"kinematics": "goniometer"})
    mic.move_stage(StagePosition(z=1 * UM, alpha=5 * DEG))
    snap = mic.snapshot()
    mic.move_stage(StagePosition(z=4 * UM, alpha=-5 * DEG))
    mic.restore(snap)
    assert mic.get_stage().z == pytest.approx(1 * UM)
    assert mic.stage_pose().height_error_m == pytest.approx(1 * UM)
    assert mic.stage_pose().alpha_rad == pytest.approx(5 * DEG)


def test_a_single_tilt_holder_still_reports_no_beta() -> None:
    mic = _twin({"kinematics": "goniometer"}, holder="single_tilt")
    mic.move_stage(StagePosition(z=1 * UM, alpha=3 * DEG))
    assert mic.get_stage().beta is None and mic.stage_pose().beta_rad == 0.0


# -- what a frame shows ---------------------------------------------------------------------


def _shift_px(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How far ``b``'s content sits from ``a``'s, (columns, rows), by phase correlation."""
    fa, fb = np.fft.rfft2(a - a.mean()), np.fft.rfft2(b - b.mean())
    cross = np.conj(fa) * fb
    corr = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-12), s=a.shape)
    row, col = np.unravel_index(int(np.argmax(corr)), corr.shape)
    rows, cols = a.shape
    return float((col + cols // 2) % cols - cols // 2), float((row + rows // 2) % rows - rows // 2)


def _stem(mic: TwinMicroscope, px: int = 256) -> np.ndarray:
    frames = mic.acquire_stem_frames(ScanSettings(size_px=px, dwell_time_s=2e-6), ["HAADF"])
    return np.asarray(frames[0].data, dtype=float)


def _sharpness(image: np.ndarray) -> float:
    gy, gx = np.gradient(image)
    return float(np.mean(gx * gx + gy * gy) / max(float(np.mean(image)) ** 2, 1e-12))


@pytest.fixture
def particles() -> TwinMicroscope:
    mic = _twin({"kinematics": "goniometer"}, particle_count=200)
    mic.set_field_of_view(2e-6)
    mic.set_defocus(0.0)
    return mic


def test_a_stem_frame_moves_between_two_tilts_by_the_height(particles) -> None:
    mic, a, fov, px = particles, 10 * DEG, 2e-6, 256
    mic.move_stage(StagePosition(alpha=a))
    at_height = _stem(mic)
    mic.move_stage(StagePosition(alpha=-a))
    assert _shift_px(at_height, _stem(mic)) == (0.0, 0.0)  # eucentric: nothing moves
    # 0.5 um low: the frames part by 2 dZ sin(A) = 174 nm, along y only.
    mic.move_stage(StagePosition(z=-0.5 * UM, alpha=a))
    mic.set_defocus(-0.5 * UM / math.cos(a))  # keep it in focus, as an operator would
    plus = _stem(mic)
    mic.move_stage(StagePosition(alpha=-a))
    cols, rows = _shift_px(plus, _stem(mic))
    expected_px = 2 * 0.5 * UM * math.sin(a) / (fov / px)
    assert cols == 0.0 and abs(rows) == pytest.approx(expected_px, abs=1.0)


def test_a_stem_frame_is_sharpest_at_the_eucentric_height(particles) -> None:
    mic = particles
    scores = {}
    for z_um in (-2.0, -1.0, 0.0, 1.0, 2.0):
        mic.move_stage(StagePosition(z=z_um * UM))
        scores[z_um] = _sharpness(_stem(mic))
    assert max(scores, key=scores.get) == 0.0
    assert scores[0.0] > 1.5 * scores[2.0] and scores[0.0] > 1.5 * scores[-2.0]
    assert scores[1.0] > scores[2.0] and scores[-1.0] > scores[-2.0]
    # The objective can follow the height instead: 2 um up, 2 um of defocus.
    mic.set_defocus(2.0 * UM)
    assert _sharpness(_stem(mic)) == pytest.approx(scores[0.0], rel=0.2)


def test_an_lm_look_moves_between_two_tilts_as_the_height_measurement_reads_it() -> None:
    # What ``autoacem trial height`` does: FluCam looks at alpha = +A and -A,
    # at two heights; the shift is linear in Z and the height where it vanishes follows.
    mic = _twin(
        {"kinematics": "goniometer", "specimen_height_m": 6 * UM},
        sample="half_grid",
        lamella_count=2,
        carrier="vendor",
        carrier_response="measured",
        # The registration lands on its pixel at a steady current (the cold FEG's fall, §3.46).
        models={"cold_feg": False},
    )
    x0, y0, x1, y1 = mic._sample.lamella_boxes[0]
    mic.set_optical_mode(OpticalMode.TEM)
    mic.set_screen_inserted(True)
    mic.set_objective_lens_mode("LM")
    mic.set_magnification("LM 1150 x")
    mic.set_beam_diameter(1.5e-4)
    mic.set_column_valves(True)
    mic.move_stage(StagePosition(x=(x0 + x1) / 2, y=(y0 + y1) / 2))
    a = 10 * DEG

    def pair(z: float) -> float:
        looks = []
        for alpha in (a, -a):
            mic.move_stage(StagePosition(z=z, alpha=alpha))
            frame = mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.05))
            looks.append((np.asarray(frame.data, dtype=float), frame.metadata.pixel_size_m))
        (plus, px), (minus, _) = looks
        # A patch on the lamella, as euc_pair.py matches one: the beam's own edge stays where
        # it is between the two looks, and the whole frame would register on that.
        patch = (slice(384, 640), slice(384, 640))
        cols, rows = _shift_px(plus[patch], minus[patch])
        return math.hypot(cols, rows) * px * (1.0 if rows >= 0 else -1.0)

    z_a, z_b = 0.0, 4 * UM
    s_a, s_b = pair(z_a), pair(z_b)
    assert abs(s_a) == pytest.approx(2 * 6 * UM * math.sin(a), abs=0.1 * UM)
    slope = (s_b - s_a) / (z_b - z_a)
    assert abs(slope) == pytest.approx(2 * math.sin(a), rel=0.05)
    found = z_a - s_a / slope
    mic.move_stage(StagePosition(alpha=0.0))
    assert found == pytest.approx(mic.eucentric_z(), abs=0.3 * UM)
    assert mic.eucentric_z() == pytest.approx(-6 * UM)
