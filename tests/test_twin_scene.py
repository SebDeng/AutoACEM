"""A seeded specimen world from autoacem_scene behind the twin's sample (DESIGN §3.38):
each detector's share of the beam makes the counts, and the world's labels are the truth."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.instrument.microscope import OpticalMode
from autoacem.instrument.types import CameraSettings, ScanSettings, StagePosition

SPEC = {"lamella_count": [2, 2], "lamella_phase": "SrTiO3", "lamella_missing_fraction": 0.0}


def _twin(seed: int = 5, **scene) -> TwinMicroscope:
    return TwinMicroscope(
        TwinBackendConfig(
            sample="scene_half_grid", seed=seed, ht_v=300e3, aperture_rad=0.030,
            probe_current_a=50e-12, scene={**SPEC, **scene},
        )
    )  # fmt: skip


def _lamellae(mic: TwinMicroscope) -> list[dict]:
    truth = mic._sample.instances((0.0, -0.45e-3), 3.2e-3)
    return [t for t in truth if t["cls"] == "lamella"]


def _over(mic: TwinMicroscope, box: list[float], fov_m: float = 20e-6) -> None:
    mic.move_stage(StagePosition(x=0.5 * (box[0] + box[2]), y=0.5 * (box[1] + box[3])))
    mic.set_field_of_view(fov_m)
    mic.unblank_beam()


def _frame(mic: TwinMicroscope, dwell_s: float = 2e-6, px: int = 128) -> np.ndarray:
    frames = mic.acquire_stem_frames(ScanSettings(size_px=px, dwell_time_s=dwell_s), ["HAADF"])
    return np.asarray(frames[0].data, dtype=float)


@pytest.fixture(scope="module")
def scene():
    mic = _twin()
    (first, _) = _lamellae(mic)
    _over(mic, first["box_m"])
    return mic, first


def test_a_scene_twin_scans_its_detectors_and_its_lamella(scene) -> None:
    mic, _ = scene
    assert mic.list_stem_detectors() == [g.name for g in mic._config.detectors]
    image = _frame(mic)
    assert image.shape == (128, 128)
    assert image.std() > 0.2 * image.mean() > 0.0  # a lamella on its post, not a flat field


def test_the_counts_are_electrons_and_follow_the_dose(scene) -> None:
    """As on the wave path: the detector's share of the beam, times the electrons a dwell brings."""
    mic, _ = scene
    once, twice = _frame(mic, 2e-6).mean(), _frame(mic, 4e-6).mean()
    assert twice == pytest.approx(2.0 * once, rel=0.05)
    electrons = 50e-12 * 2e-6 / 1.602176634e-19
    assert 0.0 < once < electrons  # a share of the beam, never more than all of it


def test_the_truth_names_what_is_in_the_field(scene) -> None:
    mic, first = scene
    seen = {t["cls"] for t in mic.scene_instances(px=128)}
    assert {"lamella", "pt_cap", "thin_window"} <= seen
    (here,) = [t for t in mic.scene_instances(px=128) if t["cls"] == "lamella"]
    assert here["id"] == first["id"]
    mic.move_stage(StagePosition(x=0.0, y=-1.4e-3))  # deep inside the disc's metal, no lamella
    assert "lamella" not in {t["cls"] for t in mic.scene_instances(px=64)}
    _over(mic, first["box_m"])


def test_seeds_draw_different_worlds() -> None:
    a = [t["box_m"] for t in _lamellae(_twin(5))]
    b = [t["box_m"] for t in _lamellae(_twin(6))]
    assert a != b


def test_a_tilted_stage_reads_the_world_back_on_its_own_pitch(scene) -> None:
    mic, _ = scene
    mic.move_stage(StagePosition(alpha=math.radians(30.0)))
    try:
        image = _frame(mic, px=96)
        assert image.shape == (96, 96) and image.std() > 0.0
    finally:
        mic.move_stage(StagePosition(alpha=0.0))


def test_a_frame_finer_than_the_floor_draws_the_field_it_was_asked(scene) -> None:
    """Below ``MIN_PIXEL_M`` the world is drawn at the floor over the field asked and read back
    on the twin's axes: a lamella's edge 25 nm left of the field's centre lands at the same place
    in a 0.2 nm-pixel frame as in a 1 nm one (it once landed 20 nm off, the field 2.5x too wide)."""
    from autoacem.adapters.twin_scene import MIN_PIXEL_M

    mic, first = scene
    sample = mic._sample
    middle = (0.5 * (first["box_m"][0] + first["box_m"][2]), 0.5 * (first["box_m"][1] + first["box_m"][3]))
    near = next(t for t in sample.instances(middle, 30e-6, px=256) if t["cls"] == "lamella")
    x_edge, y_at = near["box_m"][2], near["box_m"][1] + 1.5e-6  # its right edge, onto vacuum
    near = next(t for t in sample.instances((x_edge, y_at), 2e-6, px=256) if t["cls"] == "lamella")
    x_edge = near["box_m"][2]  # to 8 nm
    fov = 100e-9

    def edge(pitch: float) -> float:
        n = round(fov / pitch)
        xs = x_edge + 25e-9 - fov / 2 + (np.arange(n) + 0.5) * pitch
        ys = y_at - fov / 2 + (np.arange(n) + 0.5) * pitch
        share = sample.detector_fraction(
            xs, ys, "HAADF", mic._config.detectors, mic.get_camera_length()
        )
        assert share.shape == (n, n)
        row = share[n // 2]
        assert row[0] > 0.2 > row[-1]  # lamella on the left, vacuum on the right
        return float(xs[np.argmax(row < 0.5 * row.max())])

    assert 0.2e-9 < MIN_PIXEL_M < 1e-9
    coarse, fine = edge(1e-9), edge(0.2e-9)
    assert abs(coarse - (x_edge + 25e-9)) > 10e-9  # off the centre, so a scale error would show
    assert fine == pytest.approx(coarse, abs=1.5e-9)


def test_a_turned_carrier_is_not_built_yet() -> None:
    with pytest.raises(NotImplementedError):
        TwinMicroscope(
            TwinBackendConfig(sample="scene_half_grid", carrier_rotation_rad=0.3, scene=SPEC)
        )


def test_other_samples_have_no_scene_truth() -> None:
    assert TwinMicroscope(TwinBackendConfig()).scene_instances() == []


def test_an_analogue_haadf_reads_a_level_with_an_offset_and_saturates() -> None:
    """As on the column (DESIGN §3.38): the share's level whatever the dwell, the vacuum at the
    detector's offset, and 65535 the most a pixel reads. The offset is the detector's own since
    its levels (DESIGN §3.14.1): about 1450 counts at the HAADF's -1.752, where this test once
    put 1430 through the noise block's ``detector_offset_counts``."""
    mic = TwinMicroscope(
        TwinBackendConfig(
            sample="scene_half_grid", seed=5, ht_v=300e3, aperture_rad=0.030,
            probe_current_a=50e-12, scene=SPEC, haadf_full_scale_counts=80000.0,
        )
    )  # fmt: skip
    (first, _) = _lamellae(mic)
    _over(mic, first["box_m"])
    short, long = _frame(mic, 2e-6), _frame(mic, 8e-6)
    assert long.mean() == pytest.approx(short.mean(), rel=0.03)  # a level, not a count of dwell
    mic.move_stage(StagePosition(x=0.0, y=0.4e-3))  # out over the vacuum beyond the flat edge
    vacuum = _frame(mic, px=64)
    assert float(np.median(vacuum)) == pytest.approx(1450.0, abs=5.0)
    hot = TwinMicroscope(
        TwinBackendConfig(
            sample="scene_half_grid", seed=5, ht_v=300e3, aperture_rad=0.030,
            probe_current_a=50e-12, scene=SPEC, haadf_full_scale_counts=400000.0,
        )
    )  # fmt: skip
    _over(hot, first["box_m"])
    assert _frame(hot).max() == 65535  # the frame's dtype is the detector's range


def test_a_lamella_of_the_fib_process_says_how_it_was_thinned() -> None:
    """The scene's FIB process model (DESIGN §3.38) behind the twin: the truth names the
    thinning, and a window whose thinning stopped past its aim broke through."""
    mic = _twin(
        lamella_count=[1, 1], lamella_cap_far_fraction=0.0, window_count=[1, 1],
        thinning_model="fib", fib_inverted_fraction=0.0, fib_tilt_error_deg=[0.43, 0.43],
        window_nm=[40.0, 40.0], fib_endpoint_error_nm=[-100.0, -100.0], curtain_fraction=0.0,
    )  # fmt: skip
    (lam,) = _lamellae(mic)
    assert lam["attrs"]["thinning"] == "top_down"
    _over(mic, lam["box_m"], fov_m=max(lam["box_m"][2] - lam["box_m"][0], 10e-6))
    (window,) = [t for t in mic.scene_instances(px=256) if t["cls"] == "thin_window"]
    assert window["attrs"]["broken"] == 1 and window["attrs"]["through_side"] == "far"
    assert window["attrs"]["tilt_error_deg"] == pytest.approx(0.43)


@pytest.mark.parametrize(
    ("world", "wanted"),
    [("films_on_grid", "film_1L"), ("particles_on_film", "agglomerate")],
)
def test_films_and_particles_are_scene_worlds_too(world: str, wanted: str) -> None:
    """Grids and films (DESIGN §3.38): a TEM grid with 2D films, and particles on a support film, behind
    the same scene sample; its truth names what is in the field, and its counts are electrons."""
    mic = TwinMicroscope(
        TwinBackendConfig(
            sample="scene_half_grid", seed=5, ht_v=300e3, aperture_rad=0.030,
            probe_current_a=50e-12, scene={"world": world},
        )
    )  # fmt: skip
    wide = mic._sample.instances((0.0, 0.0), 200e-6, px=256)
    assert mic._sample.world_name == world
    target = max((t for t in wide if t["cls"] == wanted), key=lambda t: t["pixels"])
    _over(mic, target["box_m"], fov_m=5e-6)
    seen = {t["cls"] for t in mic.scene_instances(px=128)}
    assert wanted in seen
    short, long = _frame(mic, 2e-6), _frame(mic, 8e-6)
    assert short.mean() > 0.0
    assert long.mean() == pytest.approx(4.0 * short.mean(), rel=0.15)  # dose-true


def test_a_scene_world_must_be_one_the_twin_has() -> None:
    with pytest.raises(ValueError, match="scene world"):
        TwinMicroscope(TwinBackendConfig(sample="scene_half_grid", scene={"world": "mems_chip"}))


def test_a_scene_world_has_a_tem_description() -> None:
    """The twin's TEM path reads a scene world (DESIGN §3.38): each scene phase as a phase of
    its own composition on the open share, and the grid's bars as what stops the beam."""
    from autoacem.adapters.twin_tem_content import tem_maps

    mic = TwinMicroscope(TwinBackendConfig(sample="scene_half_grid", seed=5, scene={"world": "particles_on_film"}))
    sample = mic._sample
    wide = sample.instances((0.0, 0.0), 200e-6, px=256)
    bar = next(t for t in wide if t["cls"] == "grid_bar")
    square = max((t for t in wide if t["cls"] == "square"), key=lambda t: t["pixels"])
    sx, sy = (square["box_m"][0] + square["box_m"][2]) / 2, (square["box_m"][1] + square["box_m"][3]) / 2
    xs = sx + np.linspace(-1e-6, 1e-6, 64)
    ys = sy + np.linspace(-1e-6, 1e-6, 64)
    content = tem_maps(sample, xs, ys)
    assert content.opaque.max() < 0.01 and content.phases
    assert all(p.key.startswith("scene ") and p.composition for p, _ in content.phases)
    assert sum(float(a.sum()) for _, a in content.phases) > 0.0
    # on a bar, all of it stops the beam: find a bar pixel from the truth's box
    bx = np.linspace(bar["box_m"][0], bar["box_m"][2], 256)
    by = np.full(1, (bar["box_m"][1] + bar["box_m"][3]) / 2)
    over = tem_maps(sample, bx, np.array([by[0], by[0] + 1e-9]))
    assert over.opaque.max() > 0.99


def test_an_lm_look_of_a_scene_grid_shows_its_bar_dark_and_its_square_lit() -> None:
    mic = TwinMicroscope(TwinBackendConfig(sample="scene_half_grid", seed=5, scene={"world": "particles_on_film"}))
    wide = mic._sample.instances((0.0, 0.0), 200e-6, px=256)
    square = max((t for t in wide if t["cls"] == "square"), key=lambda t: t["pixels"])
    mic.set_column_valves(False)
    mic.set_optical_mode(OpticalMode.TEM)
    mic.set_screen_inserted(True)
    mic.set_objective_lens_mode("LM")
    mic.set_magnification("LM 1150 x")
    mic.set_beam_diameter(1.5e-4)
    mic.set_column_valves(True)
    # the square's edge at the field's middle: bar on one side, film on the other
    mic.move_stage(StagePosition(x=square["box_m"][2], y=(square["box_m"][1] + square["box_m"][3]) / 2))
    look = np.asarray(mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.05)).data, float)
    rows = slice(look.shape[0] // 2 - 20, look.shape[0] // 2 + 20)
    left, right = float(np.median(look[rows, 300:450])), float(np.median(look[rows, 600:750]))
    lit, dark = max(left, right), min(left, right)
    assert dark < 0.1 * lit


def test_a_hole_in_the_support_reads_brighter_in_tem() -> None:
    """Mass-thickness: with the objective aperture in, the open hole passes more of the beam
    than the amorphous carbon around it."""
    mic = TwinMicroscope(
        TwinBackendConfig(sample="scene_half_grid", seed=5, ht_v=300e3, scene={"world": "films_on_grid"})
    )
    wide = mic._sample.instances((0.0, 0.0), 200e-6, px=256)
    square = max((t for t in wide if t["cls"] == "square"), key=lambda t: t["pixels"])
    middle = ((square["box_m"][0] + square["box_m"][2]) / 2, (square["box_m"][1] + square["box_m"][3]) / 2)
    hole = next(t for t in mic._sample.instances(middle, 20e-6, px=256) if t["cls"] == "hole")
    mic.set_column_valves(False)
    mic.set_optical_mode(OpticalMode.TEM)
    mic.set_screen_inserted(True)
    mic.set_objective_lens_mode("HM")
    mic.set_magnification("SA 2150 x")
    mic.set_beam_diameter(20e-6)
    mic.set_column_valves(True)
    mic.move_stage(StagePosition(x=(hole["box_m"][0] + hole["box_m"][2]) / 2, y=(hole["box_m"][1] + hole["box_m"][3]) / 2))
    # Without an objective aperture thin carbon barely shows (0.2 %); the aperture cuts what it
    # scatters.
    mic.set_aperture("objective", "40")
    look = mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5))
    data, px = np.asarray(look.data, float), look.metadata.pixel_size_m
    c, r = data.shape[0] // 2, int(0.3 * (hole["box_m"][2] - hole["box_m"][0]) / px)
    inside = float(np.median(data[c - r : c + r, c - r : c + r]))
    lit = data[data > 0.5 * np.percentile(data, 99)]
    assert inside > 1.006 * float(np.median(lit))  # 1.2 % on this seed
