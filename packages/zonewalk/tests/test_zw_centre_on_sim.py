"""Bringing the spot to the field's centre, on the simulator, after a walk or not."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from zonewalk.backends.sim import SimColumn
from zonewalk.errors import Refused
from zonewalk.geometry import frame_offset_nm
from zw_helpers import SEED, drive, events, scenario


def _place(sim: SimColumn) -> np.ndarray:
    return frame_offset_nm(sim.d.park, sim.scenario.field_nm) - np.array(sim.d.shift_nm)


@pytest.fixture
def walked(sim, profile, paths) -> SimColumn:
    assert drive("walk", sim, profile, paths)["status"] == "done"
    return sim


def test_after_a_walk_the_on_zone_place_is_at_the_centre(walked, profile, paths) -> None:
    sim = walked
    place = _place(sim)
    result = drive("centre", sim, profile, paths)
    assert result["status"] == "done", result["reason"]
    now = place + np.array(sim.d.shift_nm)
    # Where the place truly is now, not where the tool thinks it is.
    assert np.hypot(*now) < profile.centre.tol_nm + 15.0
    assert result["residual_nm"] <= profile.centre.tol_nm
    # A mirror-image error would leave it this far off.
    assert np.hypot(*sim.true_pole_mrad(_place(sim))) < 8.0
    assert result["check"]["s90"] >= profile.centre.verify_s90


def test_it_takes_the_rounds_the_real_runs_took(walked, profile, paths) -> None:
    result = drive("centre", walked, profile, paths)
    assert 1 <= len(result["moves"]) <= profile.centre.rounds
    assert result["moves"][0]["quality"] > profile.frame.min_quality


def test_the_probe_ends_on_the_spot(walked, profile, paths) -> None:
    sim = walked
    place = _place(sim)
    result = drive("centre", sim, profile, paths)
    assert np.hypot(*(_place(sim) - place)) <= 2.0 * profile.centre.tol_nm
    assert result["left"]["park"] == pytest.approx(sim.d.park)
    assert sim.d.blanked


def test_the_field_stays_off_the_burns(walked, profile, paths) -> None:
    result = drive("centre", walked, profile, paths)
    left = result["left"]
    assert left["nearest_look_nm"] >= 15.0
    # Parked looks are 10^6 e/A^2 and more. Under the probe there is only what the frames left.
    assert left["dose_under_probe_e_per_a2"] < 5.0


def test_a_frame_that_leaves_the_beam_open_is_closed_and_noted(walked, profile, paths) -> None:
    result = drive("centre", walked, profile, paths)
    frames = [e for e in events(result) if e["event"] == "frame"]
    assert frames and all(e["found_beam_open"] for e in frames)
    assert walked.d.blanked


def test_the_frames_are_booked_on_the_field(walked, profile, paths) -> None:
    before = walked.d.scans
    result = drive("centre", walked, profile, paths)
    n = walked.d.scans - before
    assert result["dose"]["frames"] == n
    frames = [e for e in events(result) if e["event"] == "frame"]
    assert sum(e["dose_e_per_a2"] for e in frames) == pytest.approx(
        n * 74e-12 * 512**2 * 1e-6 / 1.602176634e-19 / 55600.0**2, rel=1e-6
    )


def test_when_the_zone_does_not_come_with_it_it_fails_and_says_so(profile, paths) -> None:
    """A spot off the patch, centred: the check look reads what is really there. This is what
    catches a mirror-image error: the stage moves the spot to the field's centre, and the zone is not there."""
    sim = SimColumn(seed=SEED)
    result = drive("centre", sim, profile, paths)
    assert result["status"] == "failed"
    assert "did not come with it" in result["reason"]
    assert result["residual_nm"] <= profile.centre.tol_nm


def test_centring_with_a_wrong_map_stops_when_it_gets_worse(profile, paths) -> None:
    sim = SimColumn(scenario(start_park=(0.3, 0.3)), seed=SEED)
    mirrored = np.array(profile.centre.stage_map) * -1.0
    bad = replace(
        profile,
        centre=replace(profile.centre, stage_map=tuple(tuple(r) for r in mirrored.tolist())),
    )
    result = drive("centre", sim, bad, paths)
    assert result["status"] == "failed"
    assert "further off" in result["reason"]
    assert sim.d.stage_moves == 1


def test_a_move_over_the_cap_is_refused_before_it_goes(profile, paths) -> None:
    sim = SimColumn(scenario(start_park=(0.05, 0.05)), seed=SEED)
    small = replace(profile, centre=replace(profile.centre, max_move_um=1.0))
    result = drive("centre", sim, small, paths)
    assert result["status"] == "refused"
    assert "over 1 um" in result["reason"]
    assert sim.d.stage_moves == 0


def test_past_the_tilt_bound_it_is_refused_before_any_dose(sim, profile, paths) -> None:
    sim.d.tilt_deg["alpha"] = 40.0
    with pytest.raises(Refused, match="alpha is .40.00 deg"):
        drive("centre", sim, profile, paths)
    assert sim.open_seconds() == 0.0 and sim.d.scans == 0


def test_a_tilt_range_the_column_will_not_give_is_not_unlimited(sim, profile, paths) -> None:
    sim.overrides["tilt_limits_deg"] = {"beta": (-29.7, 29.7)}
    with pytest.raises(Refused, match="unknown is not unlimited"):
        drive("centre", sim, profile, paths)
    assert sim.d.scans == 0


def test_a_stage_with_no_known_travel_is_refused(sim, profile, paths) -> None:
    sim.overrides["stage_limits_um"] = {"x": (-1000.0, 1000.0)}
    with pytest.raises(Refused, match="unknown is not unlimited"):
        drive("centre", sim, profile, paths)
    assert sim.d.scans == 0


def test_a_move_past_the_travel_is_refused(profile, paths) -> None:
    sim = SimColumn(scenario(start_park=(0.3, 0.3)), seed=SEED)
    stage = sim.d.stage_um
    sim.overrides["stage_limits_um"] = {
        "x": (stage["x"] - 0.1, stage["x"] + 0.1),
        "y": (stage["y"] - 0.1, stage["y"] + 0.1),
    }
    result = drive("centre", sim, profile, paths)
    assert result["status"] == "refused"
    assert "past its travel" in result["reason"]
    assert sim.d.stage_moves == 0


def test_closed_valves_are_refused_before_any_dose(sim, profile, paths) -> None:
    sim.valves_closed = True
    with pytest.raises(Refused, match="column valves"):
        drive("centre", sim, profile, paths)
    assert sim.d.scans == 0


def test_frames_of_noise_end_the_run(sim, profile, paths) -> None:
    """The column valves can close while the frames keep coming: the frames are noise, and the run ends."""
    sim.overrides["valves"] = "Opened"  # the valves read open, and the frames say otherwise
    sim.valves_closed = True
    result = drive("centre", sim, profile, paths)
    assert result["status"] == "failed"
    assert "noise only" in result["reason"]
    assert sim.d.stage_moves == 0


def test_a_scan_that_fails_closes_the_beam_and_books_the_frame(sim, profile, paths) -> None:
    def fails(s: SimColumn) -> None:
        s.d.blanked = False
        raise OSError("the scan went away")

    sim.on_scan = fails
    result = drive("centre", sim, profile, paths)
    assert result["status"] == "failed"
    assert "the scan went away" in result["reason"]
    assert sim.d.blanked
    assert result["dose"]["frames"] == 1


def test_a_frame_that_does_not_register_ends_the_run(walked, profile, paths) -> None:
    strict = replace(profile, frame=replace(profile.frame, min_quality=1e9))
    result = drive("centre", walked, strict, paths)
    assert result["status"] == "failed"
    assert "does not register" in result["reason"]
    assert walked.d.stage_moves == 1


def test_a_budget_stops_a_frame_at_the_place_under_the_probe(profile, paths) -> None:
    sim = SimColumn(seed=SEED)
    first = drive("look", sim, profile, paths, budget=1e7)
    assert first["status"] == "done"
    budget = first["dose"]["peak_e_per_a2"] + 0.01  # room for less than one frame
    tight = replace(profile, centre=replace(profile.centre, verify_offset_nm=0.0))
    result = drive("centre", sim, tight, paths, budget=budget)
    assert result["status"] == "refused"
    assert "frame" in result["reason"] and "budget" in result["reason"]
    assert sim.d.scans == 0


def test_a_stop_during_centring_says_where_things_stand(walked, profile, paths) -> None:
    paths.stop_file.parent.mkdir(parents=True, exist_ok=True)

    def stop_now(s: SimColumn) -> None:
        if s.d.stage_moves == 1:
            paths.stop_file.write_text("", encoding="utf-8")

    walked.on_scan = stop_now
    result = drive("centre", walked, profile, paths)
    assert result["status"] == "stopped"
    assert walked.d.stage_moves == 1
    assert "cannot stop a stage move" in result["left"]["note"]
    assert result["left"]["stage_um"] == walked.d.stage_um
    assert walked.d.blanked


def test_a_field_other_than_the_profiles_is_refused(sim, profile, paths) -> None:
    sim.overrides["field_nm"] = 37.0
    with pytest.raises(Refused, match="field"):
        drive("walk", sim, profile, paths)
    assert sim.open_seconds() == 0.0


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"optical_mode": "Tem"}, "STEM"),
        ({"vacuum": "Pumping"}, "vacuum"),
        ({"vacuum": None}, "vacuum"),
        ({"scan_rotation_rad": 0.1}, "scan rotation"),
        ({"scan_rotation_rad": None}, "scan rotation"),
        ({"park": (0.01, 0.5)}, "park"),
        ({"park": None}, "park"),
    ],
)
def test_each_refusal_comes_before_any_dose(sim, profile, paths, override, match) -> None:
    sim.overrides.update(override)
    with pytest.raises(Refused, match=match):
        drive("walk", sim, profile, paths)
    assert sim.open_seconds() == 0.0
