"""One switch for imaging damage (DESIGN §3.38): ``dose_from_imaging`` decides, for every damage
and mass-change model of the twin, whether imaging dose damages, and it is off by default. A park
and an exposure always damage, the wave path's standing rule (DESIGN §3.38, "Which dose damages the
wave path's atoms"), which the one switch keeps. The dose account books every dose either way.

Each model is held three ways: off, a frame leaves its specimen as it was while the account books
the frame; on, the frame damages; and a park damages either way."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters import twin_damage, twin_dose, twin_release
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import ContaminationSpec, TwinBackendConfig, TwinContaminationConfig
from autoacem.instrument.microscope import OpticalMode
from autoacem.instrument.types import (
    BeamShift,
    CameraSettings,
    DiffractionSettings,
    FourDSettings,
    ScanSettings,
    StagePosition,
)

E = 1.602176634e-19
SWITCH = pytest.mark.parametrize("on", [False, True], ids=["off", "on"])


def _kinds(twin: TwinMicroscope) -> list[str]:
    return [event.kind for event in twin.dose_account()]


# -- the rule -------------------------------------------------------------------------------


def test_the_switch_is_off_by_default() -> None:
    assert TwinBackendConfig().dose_from_imaging is False


@pytest.mark.parametrize(
    ("kind", "off", "on"),
    [
        ("park", True, True),
        ("exposure", True, True),
        ("scan", False, True),
        ("4d", False, True),
        ("look", False, True),
        ("tem", False, True),
    ],
)
def test_parks_and_exposures_always_damage_and_imaging_only_with_the_switch(
    kind: str, off: bool, on: bool
) -> None:
    assert twin_dose.damages(kind, False) is off
    assert twin_dose.damages(kind, True) is on


def test_damaging_keeps_the_account_s_order_and_only_what_damages() -> None:
    events = [
        twin_dose.DoseEvent(kind, 0.0, 0.0, 1e-9, 1e-9, False, 1.0, float(t))
        for t, kind in enumerate(["scan", "park", "look", "exposure", "4d", "tem"])
    ]
    assert [e.kind for e in twin_dose.damaging(events, False)] == ["park", "exposure"]
    assert twin_dose.damaging(events, True) == events


def test_the_switch_is_part_of_the_world_s_fingerprint() -> None:
    off = TwinBackendConfig(sample="mos2", seed=3)
    on = TwinBackendConfig(sample="mos2", seed=3, dose_from_imaging=True)
    assert twin_release.world_fingerprint(off) != twin_release.world_fingerprint(on)


# -- the analytic MoS2 monolayer: knock-on as vacancies (twin_vacancies) ---------------------


def _mos2(on: bool) -> TwinMicroscope:
    mic = TwinMicroscope(
        TwinBackendConfig(
            sample="mos2", seed=3, vacancy_fraction=0.0, ht_v=300e3, aperture_rad=0.030,
            probe_current_a=25e-12, dose_from_imaging=on,
            models={"cold_feg": False},  # the declared current, booked to the electron
        ),
        events=None,
    )  # fmt: skip
    mic.unblank_beam()
    mic.set_field_of_view(2e-9)
    mic.set_defocus(0.0)
    return mic


# 3 x 10^5 e/A^2 over the 2 nm field, where sigma D at 300 kV is about 0.5: on 47 sites, 6
# vacancies and a pore of 14 cells once the next render brings the sites up to their dose.
_ATOMIC = ScanSettings(size_px=128, dwell_time_s=48e-6)
_LOOK = ScanSettings(size_px=64, dwell_time_s=1e-6)


@SWITCH
def test_a_frame_knocks_sulfur_out_of_the_analytic_mos2_only_with_the_switch(on: bool) -> None:
    mic = _mos2(on)
    before = mic.render_ideal(_LOOK)
    mic.acquire_stem_frames(_ATOMIC, ["HAADF"])
    after = mic.render_ideal(_LOOK)
    (frame,) = mic.dose_account()
    assert frame.kind == "scan"
    assert frame.electrons == pytest.approx(25e-12 * 48e-6 * 128 * 128 / E)
    assert mic.dose_at(0.0, 0.0) == pytest.approx(frame.e_per_a2)
    vacancies = mic._sample.vacancies
    if on:
        assert len(vacancies.vacant) + len(vacancies.pores) > 10
        assert not np.array_equal(before, after)
    else:
        assert not vacancies.vacant and not vacancies.pores
        assert np.array_equal(before, after)


@SWITCH
def test_a_park_knocks_sulfur_out_of_the_analytic_mos2_either_way(on: bool) -> None:
    mic = _mos2(on)
    # one second at 25 pA on the 2 nm spot a probe at rest burns: about 5 x 10^5 e/A^2
    mic.park_beam(BeamShift(x=0.0, y=0.0), 1.0)
    mic.unpark_beam()
    mic.render_ideal(_LOOK)
    assert _kinds(mic) == ["park"]
    assert len(mic._sample.vacancies.vacant) > 0


# The trial's FluCam look (configs/twin-trial.yaml, ``zone_look``).
_ZONE_LOOK = {
    "disc_px": (518.0, 498.0), "disc_radius_px": 82.0,
    "pole_px_per_deg": ((16.0, 40.0), (40.0, -18.0)), "star_turn_deg": 52.0,
    "reference_charge_c": 8.75e-11,
}  # fmt: skip


@SWITCH
def test_a_look_knocks_sulfur_out_of_the_analytic_mos2_only_with_the_switch(on: bool) -> None:
    """A FluCam look rests the probe on one spot, as a park does, but the one rule counts it as
    imaging, as the wave path's rule does. Whether a look should always damage is
    open (DESIGN §3.38, "One switch for imaging damage", Limits): this pins the rule as
    it stands."""
    mic = TwinMicroscope(
        TwinBackendConfig(
            sample="mos2", seed=3, vacancy_fraction=0.0, ht_v=300e3, aperture_rad=0.030,
            probe_current_a=25e-12, zone_look=_ZONE_LOOK, dose_from_imaging=on,
        ),
        events=None,
    )  # fmt: skip
    mic.unblank_beam()
    mic.set_field_of_view(2e-9)
    mic.set_defocus(0.0)
    mic.set_screen_inserted(True)
    mic.set_column_valves(True)
    mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=1.0))
    (look,) = mic.dose_account()
    # one second at 25 pA on the 2 nm spot, as the park above: about 5 x 10^5 e/A^2
    assert look.kind == "look" and look.e_per_a2 > 3e5
    mic.render_ideal(_LOOK)
    vacancies = mic._sample.vacancies
    assert bool(vacancies.vacant or vacancies.pores) is on
    # A look reaches neither the sputter nor the contamination ledger, with the switch or not.
    assert mic.dose_ledger()["points"] == 0


# -- a scene world: knock-on and the truth (twin_damage) ------------------------------------


def _films(on: bool, **world: object) -> TwinMicroscope:
    return TwinMicroscope(
        TwinBackendConfig(
            sample="scene_half_grid", seed=5, ht_v=300e3, aperture_rad=0.030, probe_current_a=50e-12,
            scene={"world": "films_on_grid", "film_phase": "MoS2"}, dose_from_imaging=on, **world,
        ),
        events=None,
    )  # fmt: skip


def _over_a_hole(mic: TwinMicroscope) -> tuple[float, float]:
    wide = mic._sample.instances((0.0, 0.0), 200e-6, px=256)
    sq = max((t for t in wide if t["cls"] == "square"), key=lambda t: t["pixels"])
    middle = ((sq["box_m"][0] + sq["box_m"][2]) / 2, (sq["box_m"][1] + sq["box_m"][3]) / 2)
    hole = next(t for t in mic._sample.instances(middle, 12e-6, px=256) if t["cls"] == "hole")
    return ((hole["box_m"][0] + hole["box_m"][2]) / 2, (hole["box_m"][1] + hole["box_m"][3]) / 2)


@pytest.fixture(scope="module")
def hole() -> tuple[float, float]:
    """A hole of the films world, which is the same whatever the switch says."""
    return _over_a_hole(_films(False))


@SWITCH
def test_a_frame_damages_a_scene_film_only_with_the_switch(on: bool, hole) -> None:
    mic = _films(on)
    x, y = hole
    mic.move_stage(StagePosition(x=x, y=y))
    mic.set_field_of_view(20e-9)
    mic.unblank_beam()
    xs, ys = x + np.linspace(-5e-9, 5e-9, 16), y + np.linspace(-5e-9, 5e-9, 16)
    args = ("HAADF", mic._config.detectors, mic._camera_length_m)
    before = mic._sample.detector_fraction(xs, ys, *args)
    for _ in range(2):  # 2 x 6.4 x 10^4 e/A^2 (50 pA, 64 x 64 x 2 ms over 20 nm)
        mic.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=2e-3), ["HAADF"])
    after = mic._sample.detector_fraction(xs, ys, *args)
    assert _kinds(mic) == ["scan", "scan"]
    (film,) = [t for t in mic.scene_instances(px=64) if t["cls"] == "film_1L"]
    # the truth reports the dose the account booked on the film, whatever it did
    spent = sum(e.e_per_a2 for e in mic.dose_account())
    assert film["attrs"]["dose_e_a2"] == pytest.approx(spent, rel=0.01)
    if on:
        lost = float(twin_damage.lost_share("MoS2", np.array(spent), 300e3))
        assert film["attrs"]["knocked_out_share"] == pytest.approx(lost, rel=0.01)
        assert after.mean() < before.mean()
    else:
        assert film["attrs"]["knocked_out_share"] == 0.0
        assert np.array_equal(before, after)


@pytest.mark.parametrize(
    ("on", "still"), [(False, False), (True, True), (True, False)], ids=["off", "on-still", "on"]
)
def test_what_a_scene_view_shows_of_two_frames(on: bool, still: bool, hole) -> None:
    """The view as a frame renders it, the sputter stand-in's removal (DESIGN §3.12) included,
    over MoS2 at 300 kV after two frames of 6.4 x 10^4 e/A^2. Off, it is as it was. On, with the
    stand-in held still, knock-on alone dims it by about 1 %. On, with the stand-in at its default
    rate, the stand-in takes about three quarters of it: the switch feeds both, and a study of
    knock-on raises ``sputter_dwell_s`` too (DESIGN §3.38, "One switch for imaging damage",
    Limits)."""
    mic = _films(on, **({"sputter_dwell_s": 1e12} if still else {}))
    x, y = hole
    mic.move_stage(StagePosition(x=x, y=y))
    mic.set_field_of_view(20e-9)
    mic.unblank_beam()
    view = ScanSettings(size_px=64, dwell_time_s=1e-6)
    before = np.asarray(mic.render_ideal(view, "HAADF"), float)
    for _ in range(2):
        mic.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=2e-3), ["HAADF"])
    after = np.asarray(mic.render_ideal(view, "HAADF"), float)
    assert _kinds(mic) == ["scan", "scan"]
    drop = 1.0 - after.mean() / before.mean()
    if not on:
        assert np.array_equal(before, after)
    elif still:
        assert 0.003 < drop < 0.03
    else:
        assert drop == pytest.approx(0.73, abs=0.03)


@SWITCH
def test_a_frame_costs_a_beam_sensitive_particle_its_crystal_only_with_the_switch(on: bool) -> None:
    """Crystal loss (``twin_damage.crystalline_share``): a MAPbI3 particle keeps exp(-D / D_c) of
    its crystal, D_c 30 e/A^2 (the scene's ``materials.CRITICAL_DOSE_E_A2``). Off, a frame leaves
    it whole and the truth still reports the frame's dose; on, the crystal follows the dose."""
    mic = TwinMicroscope(
        TwinBackendConfig(
            sample="scene_half_grid", seed=5, ht_v=300e3, aperture_rad=0.030, probe_current_a=50e-12,
            scene={"world": "particles_on_film", "material": "MAPbI3"}, dose_from_imaging=on,
        ),
        events=None,
    )  # fmt: skip
    wide = mic._sample.instances((0.0, 0.0), 200e-6, px=256)
    sq = max((t for t in wide if t["cls"] == "square"), key=lambda t: t["pixels"])
    middle = ((sq["box_m"][0] + sq["box_m"][2]) / 2, (sq["box_m"][1] + sq["box_m"][3]) / 2)
    near = mic._sample.instances(middle, 4e-6, px=256)
    particle = max((t for t in near if t["cls"] == "particle"), key=lambda t: t["pixels"])
    box = particle["box_m"]
    mic.move_stage(StagePosition(x=(box[0] + box[2]) / 2, y=(box[1] + box[3]) / 2))
    mic.set_field_of_view(2.0 * max(box[2] - box[0], box[3] - box[1]))
    mic.unblank_beam()
    mic.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=4e-5), ["HAADF"])
    (frame,) = mic.dose_account()
    assert 10.0 < frame.e_per_a2 < 100.0  # about one critical dose
    seen = [t for t in mic.scene_instances(px=64) if t["cls"] == "particle"]
    assert seen
    for t in seen:
        attrs = t["attrs"]
        assert attrs["critical_dose_e_a2"] == 30.0
        assert attrs["dose_e_a2"] == pytest.approx(frame.e_per_a2, rel=0.01)
        kept = math.exp(-attrs["dose_e_a2"] / 30.0) if on else 1.0
        assert attrs["crystalline_share"] == pytest.approx(kept, rel=1e-6)


@SWITCH
def test_a_park_damages_a_scene_film_either_way(on: bool, hole) -> None:
    mic = _films(on)
    x, y = hole
    mic.move_stage(StagePosition(x=x, y=y))
    mic.unblank_beam()
    mic.park_beam(BeamShift(x=0.0, y=0.0), 0.1)
    mic.unpark_beam()
    assert _kinds(mic) == ["park"]
    # what damages the view at the spot the probe rested on, and where it did not
    here = mic._sample.dose_e_a2(np.array([x, x + 50e-9]), np.array([y]))
    assert here[0, 0] == pytest.approx(mic.dose_account()[0].e_per_a2) and here[0, 1] == 0.0


@SWITCH
def test_a_tem_exposure_damages_a_scene_film_only_with_the_switch(on: bool, hole) -> None:
    mic = _films(on)
    x, y = hole
    mic.move_stage(StagePosition(x=x, y=y))
    mic.set_optical_mode(OpticalMode.TEM)
    mic.set_screen_inserted(True)
    mic.set_column_valves(True)
    mic.unblank_beam()
    mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=1.0))
    (tem,) = mic.dose_account()
    assert tem.kind == "tem" and tem.e_per_a2 > 0.0
    damaging = float(mic._sample.dose_e_a2(np.array([tem.x_m]), np.array([tem.y_m]))[0, 0])
    assert damaging == (pytest.approx(tem.e_per_a2) if on else 0.0)


# -- the sputter stand-in (DESIGN §3.12) ------------------------------------------------------


@SWITCH
def test_a_frame_feeds_the_sputter_stand_in_only_with_the_switch(on: bool) -> None:
    mic = TwinMicroscope(TwinBackendConfig(seed=1, dose_from_imaging=on), events=None)
    mic.unblank_beam()
    mic.set_field_of_view(20e-9)
    mic.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-4), ["HAADF"])
    assert _kinds(mic) == ["scan"]
    xs = ys = np.linspace(-5e-9, 5e-9, 8)
    thinned = mic._removal(xs, ys)
    assert mic.dose_ledger() == {"points": 0, "scans": 1 if on else 0}
    assert bool(np.all(thinned > 0.0)) is on and bool(np.any(thinned > 0.0)) is on


@SWITCH
def test_a_park_feeds_the_sputter_stand_in_either_way(on: bool) -> None:
    mic = TwinMicroscope(TwinBackendConfig(seed=1, dose_from_imaging=on), events=None)
    mic.park_beam(BeamShift(x=0.0, y=0.0), 0.05)
    mic.unpark_beam()
    assert _kinds(mic) == ["park"] and mic.dose_ledger() == {"points": 1, "scans": 0}
    xs = ys = np.linspace(-1e-9, 1e-9, 21)
    assert mic._removal(xs, ys)[10, 10] > 0.5  # 1 - exp(-1) at the crater's centre


# -- contamination on the wave path (DESIGN §3.16) and the wave path's own atoms --------------

_CURRENT_A = 30e-12
_RATE = 1e-4  # A of film per e/A^2: test_contamination_growth's


def _wave(on: bool) -> TwinMicroscope:
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave", sample="mos2", seed=42, supercell=(2, 2), rotation_rad=0.0,
            vacancy_fraction=0.0, smatrix_interpolation=2, smatrix_cache_dir=None,
            probe_current_a=_CURRENT_A, crater_radius_m=1e-10, dose_from_imaging=on,
            sample_contamination=ContaminationSpec(coverage=0.0, patch_a=4.0),
            contamination=TwinContaminationConfig(growth_a_per_e_per_a2=_RATE),
        ),
        events=None,
    )  # fmt: skip
    twin.set_defocus(0.0)
    twin.set_field_of_view(2e-9)
    return twin


@SWITCH
def test_a_frame_and_a_4d_scan_grow_contamination_only_with_the_switch(on: bool) -> None:
    twin = _wave(on)
    twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-5), ["HAADF"])
    after_frame = twin.dose_ledger()["contamination_mean_a"]
    twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5)).collect()
    after_4d = twin.dose_ledger()["contamination_mean_a"]
    assert _kinds(twin) == ["scan", "4d"]
    if on:
        assert 0.0 < after_frame < after_4d
    else:
        assert after_frame == 0.0 and after_4d == 0.0
        assert twin.dose_ledger()["scans"] == 0


@SWITCH
def test_a_park_and_an_exposure_grow_contamination_either_way(on: bool) -> None:
    twin = _wave(on)
    twin.park_beam(BeamShift(), dwell_s=1e-3)
    twin.unpark_beam()
    parked = twin.dose_ledger()["contamination_mean_a"]
    twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    exposed = twin.dose_ledger()["contamination_mean_a"]
    assert _kinds(twin) == ["park", "exposure"]
    assert 0.0 < parked < exposed
    assert twin.dose_ledger()["points"] == 2


@SWITCH
def test_the_wave_path_s_atoms_read_the_same_switch(on: bool) -> None:
    """The wave path's damage reads the damaging events (``_damaging_dose_e_a2``): off, a frame's
    dose is not among them and a park's is; on, both are."""
    twin = _wave(on)
    twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-5), ["HAADF"])
    twin.park_beam(BeamShift(x=0.5e-9, y=0.0), dwell_s=1e-3)  # a 2 nm spot inside the frame
    twin.unpark_beam()
    frame, park = twin.dose_account()
    centre = twin._damaging_dose_e_a2(np.array([0.5e-9, -0.8e-9]), np.array([0.0, 0.0]))
    assert centre[0] == pytest.approx(park.e_per_a2 + (frame.e_per_a2 if on else 0.0))
    assert centre[1] == pytest.approx(frame.e_per_a2 if on else 0.0)
