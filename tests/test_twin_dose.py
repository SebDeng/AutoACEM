"""The twin's one dose account (DESIGN §3.35, piece 6): what each kind of beam time books, where,
and what a place has had."""

from __future__ import annotations

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_dose import DoseEvent
from autoacem.config import TwinBackendConfig
from autoacem.instrument.microscope import OpticalMode
from autoacem.instrument.types import (
    BeamShift,
    CameraSettings,
    ScanRegion,
    ScanSettings,
    StagePosition,
)
from twin_world import centre, mid, trial_twin

E = 1.602176634e-19
UM = 1e-6


def test_zonewalk_s_arithmetic() -> None:
    # zonewalk.dose: 74 pA for 1 s over (100 nm)^2 is about 460 e/A^2, and over the 2 nm a
    # parked probe burns, 1.5e6.
    electrons = 74e-12 * 1.0 / E
    scan = DoseEvent("scan", 0.0, 0.0, 100e-9, 100e-9, False, electrons, 0.0)
    look = DoseEvent("look", 0.0, 0.0, 2e-9, 2e-9, True, electrons, 0.0)
    assert scan.e_per_a2 == pytest.approx(462, abs=1)
    assert look.e_per_a2 == pytest.approx(1.47e6, rel=0.01)
    assert scan.covers(49e-9, -49e-9) and not scan.covers(51e-9, 0.0)
    assert look.covers(0.9e-9, 0.0) and not look.covers(0.8e-9, 0.8e-9)


def test_a_scan_books_its_electrons_over_what_it_swept() -> None:
    # The declared current, booked to the electron: the cold FEG's fall (§3.46) pinned off.
    mic = TwinMicroscope(
        TwinBackendConfig(seed=1, probe_current_a=87.5e-12, models={"cold_feg": False}), events=None
    )
    mic.set_field_of_view(5.56e-6)
    mic.move_stage(StagePosition(x=10 * UM, y=-4 * UM))
    mic.acquire_stem_frames(ScanSettings(size_px=512, dwell_time_s=2e-6), ["HAADF", "BF-S"])
    (event,) = mic.dose_account()  # one scan, however many detectors read it
    assert event.kind == "scan" and (event.x_m, event.y_m) == pytest.approx((10 * UM, -4 * UM))
    assert event.electrons == pytest.approx(87.5e-12 * 2e-6 * 512 * 512 / E)
    assert event.e_per_a2 == pytest.approx(0.0927, rel=0.01)
    # A region is a shorter scan over a smaller rectangle: the same dose per area.
    mic.acquire_stem_frames(
        ScanSettings(
            size_px=512,
            dwell_time_s=2e-6,
            region=ScanRegion(left=0.5, top=0.5, width=0.25, height=0.25),
        ),
        ["HAADF"],
    )
    part = mic.dose_account()[-1]
    assert part.width_m == pytest.approx(5.56e-6 / 4)
    assert part.e_per_a2 == pytest.approx(event.e_per_a2, rel=0.01)
    assert (part.x_m - event.x_m, part.y_m - event.y_m) == pytest.approx(
        (0.125 * 5.56e-6, 0.125 * 5.56e-6)
    )
    assert mic.dose_at(10 * UM, -4 * UM) == pytest.approx(event.e_per_a2)
    assert mic.dose_at(10 * UM + 0.7 * UM, -4 * UM + 0.7 * UM) == pytest.approx(2 * event.e_per_a2)


def test_a_blanked_beam_books_nothing_and_a_new_sample_starts_clean() -> None:
    mic = TwinMicroscope(TwinBackendConfig(seed=1), events=None)
    mic.blank_beam()
    mic.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    mic.park_beam(BeamShift(x=1e-8, y=0.0), 0.5)
    assert mic.dose_account() == []
    mic.unpark_beam()
    mic.unblank_beam()
    mic.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    assert len(mic.dose_account()) == 1
    mic.load_sample(mic.current_sample())
    assert mic.dose_account() == []


def test_a_park_s_dwell_is_a_probe_at_rest() -> None:
    mic = TwinMicroscope(TwinBackendConfig(seed=1, probe_current_a=74e-12), events=None)
    mic.park_beam(BeamShift(x=30e-9, y=-10e-9), 1.0)
    (event,) = mic.dose_account()
    assert event.kind == "park" and event.round
    assert (event.x_m, event.y_m) == pytest.approx((30e-9, -10e-9))
    assert event.e_per_a2 == pytest.approx(1.47e6, rel=0.01)  # zonewalk's 1.5e6


def test_the_trial_s_steps_each_leave_their_mark_where_they_were() -> None:
    mic = trial_twin()
    part, box = mic._sample.lamella_parts()[0], mic._sample.lamella_boxes[0]
    window = mid(part["window"])
    # An LM look: the wide TEM beam, a tiny dose over a lot of specimen.
    mic.set_optical_mode(OpticalMode.TEM)
    mic.set_screen_inserted(True)
    mic.set_objective_lens_mode("LM")
    mic.set_magnification("LM 1150 x")
    mic.set_beam_diameter(1.5e-4)
    mic.set_column_valves(True)
    centre(mic, *mid(box))
    mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.05))
    tem = mic.dose_account()[-1]
    assert tem.kind == "tem" and tem.e_per_a2 < 1e-2
    # STEM: an overview, a parked look on the window, then the atomic frame beside it.
    mic.set_column_valves(False)
    mic.set_objective_lens_mode("HM")
    mic.set_optical_mode(OpticalMode.STEM)
    mic.set_column_valves(True)
    centre(mic, *window)
    mic.set_field_of_view(5.56e-6)
    mic.acquire_stem_frames(ScanSettings(size_px=1024, dwell_time_s=2e-6), ["HAADF"])
    overview = mic.dose_account()[-1].e_per_a2
    mic.set_detector_inserted("HAADF", False)
    mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.25))
    look = mic.dose_account()[-1]
    mic.set_detector_inserted("HAADF", True)
    centre(mic, window[0] + 57e-9, window[1])  # a fresh field beside the look spot
    mic.set_field_of_view(18.5e-9)
    mic.acquire_stem_frames(ScanSettings(size_px=512, dwell_time_s=4e-6), ["HAADF"])
    atomic = mic.dose_account()[-1]
    assert [e.kind for e in mic.dose_account()] == ["tem", "scan", "look", "scan"]
    assert overview == pytest.approx(0.37, rel=0.05)
    assert look.e_per_a2 == pytest.approx(4.35e5, rel=0.02)  # a look spends its spot
    assert atomic.e_per_a2 == pytest.approx(1.67e4, rel=0.02)
    # The look spot has had the look; the fresh field 57 nm away has not.
    assert mic.dose_at(*window) > 4e5
    here = mic.stage_pose()
    assert mic.dose_at(here.x_m, here.y_m) == pytest.approx(
        tem.e_per_a2 + overview + atomic.e_per_a2, rel=1e-6
    )
