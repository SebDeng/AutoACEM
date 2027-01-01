"""The goto, end to end on the simulator: it arrives, and when the map or the column is wrong it stops."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from stemnav.backends.sim import Scenario, SimColumn, scenario_with
from stemnav.driver import StopSignal
from stemnav.errors import Refused
from stemnav.profile import Profile
from stemnav.session import Paths, run_calibrate
from stemnav_helpers import address_of_pixel, events, goto, take_reference


def _arrived(sim: SimColumn, address: np.ndarray, within_nm: float) -> float:
    off = float(np.hypot(*sim.offset_of(address)))
    assert off < within_nm, off
    return off


@pytest.mark.parametrize(("seed", "pixel"), [(1, (40.0, 40.0)), (2, (150.0, 60.0)), (3, (100.0, 170.0))])
def test_a_goto_brings_the_pixel_to_the_centre(profile: Profile, paths: Paths, seed: int, pixel) -> None:
    sim = SimColumn(seed=seed)
    ref = take_reference(sim, profile, paths)
    address = address_of_pixel(sim, ref, *pixel)
    result = goto(sim, profile, paths, ref, px=pixel)
    assert result["status"] == "done", result["reason"]
    assert result["residual_norm_nm"] <= profile.goto.tol_nm
    _arrived(sim, address, profile.goto.tol_nm + 15.0)  # the frames' measure, and the truth
    assert 1 <= result["rounds"] <= 3
    assert result["stands"]["beam_closed"] is True
    assert sim.d.blanked is True and sim.d.frames_with_beam_left_open == 0


def test_an_offset_in_nm_is_right_and_down_the_picture(profile: Profile, paths: Paths, sim: SimColumn) -> None:
    ref = take_reference(sim, profile, paths)
    # 1 um right and 0.5 um up the picture, from the centre.
    address = sim.address_of(np.array([1000.0, -500.0]))
    result = goto(sim, profile, paths, ref, nm=(1000.0, -500.0))
    assert result["status"] == "done", result["reason"]
    assert result["target_nm"] == pytest.approx([1000.0, -500.0])
    _arrived(sim, address, 45.0)


def test_every_move_ends_upward_and_the_run_starts_with_the_preload(
    profile: Profile, paths: Paths, sim: SimColumn
) -> None:
    ref = take_reference(sim, profile, paths)
    result = goto(sim, profile, paths, ref, px=(30.0, 160.0))
    assert result["status"] == "done", result["reason"]
    legs = sim.d.legs
    assert legs[:2] == [[-1.0, -1.0], [1.0, 1.0]]  # the play taken up before the first frame
    stage = [e for e in events(result) if e["event"] == "stage"]
    for move in stage:
        last = move["legs"][-1]
        assert all(v >= 0.0 for v in last), move
        assert all(abs(v) >= profile.moves.min_leg_um for leg in move["legs"] for v in leg if v)


def test_with_the_preload_the_first_move_lands_where_it_was_sent(profile: Profile, paths: Paths) -> None:
    """The simulator starts with y last moved downward: the preload is what makes the first move exact."""
    for preload, worst in ((True, 30.0), (False, 200.0)):
        sim = SimColumn(seed=4)
        p = replace(profile, moves=replace(profile.moves, preload=preload))
        ref = take_reference(sim, p, paths)
        result = goto(sim, p, paths, ref, px=(60.0, 140.0), rounds=1, tol_nm=1.0)
        first = result["moves"][0]
        miss = float(np.hypot(*np.subtract(first["seen_shift_nm"], first["predicted_shift_nm"])))
        if preload:
            assert miss < worst
        else:
            assert miss > worst  # the unknown history: up to one backlash, 0.39 um here


def test_a_map_with_the_wrong_sign_stops_after_one_move(profile: Profile, paths: Paths, sim: SimColumn) -> None:
    """One move the wrong way is all it makes: it stops there."""
    wrong = replace(profile, map=replace(profile.map, matrix=tuple(
        tuple(-v for v in row) for row in profile.map.matrix)))
    ref = take_reference(sim, wrong, paths)
    result = goto(sim, wrong, paths, ref, px=(50.0, 140.0))
    start = result["start"]["target_from_centre_nm"]  # after the preload, at the first frame
    assert result["status"] == "failed"
    assert "away from where the map said" in result["reason"] and "No more moves" in result["reason"]
    assert result["rounds"] == 1 and len(result["moves"]) == 1
    assert result["moves"][0]["agreement"] < -0.9
    assert len(sim.d.legs) == 4  # the preload's two legs and one move's two: nothing after
    # It went the wrong way once, about as far as the target was, and no further.
    after = float(np.hypot(*result["residual_nm"]))
    assert after == pytest.approx(2.0 * float(np.hypot(*start)), rel=0.15)


def test_a_map_turned_the_wrong_way_by_90_deg_stops_after_one_move(profile: Profile, paths: Paths) -> None:
    """The simulator's raster turns the other way from the profile's sense: at 90 deg, a move goes backward."""
    sim = SimColumn(scenario_with(Scenario(), {"rotation_sense": -1, "scan_rotation_deg": -110.0}), seed=1)
    ref = take_reference(sim, profile, paths)
    result = goto(sim, profile, paths, ref, px=(160.0, 40.0))
    assert result["status"] == "failed" and result["rounds"] == 1
    assert result["map"]["rotated_by_deg"] == pytest.approx(-90.0)


def test_a_mirrored_map_is_refused_before_any_frame_or_move(profile: Profile, paths: Paths, sim: SimColumn) -> None:
    ref = take_reference(sim, profile, paths)
    m = profile.map.matrix
    mirrored = replace(profile, map=replace(profile.map, matrix=((m[0][0], -m[0][1]), (m[1][0], -m[1][1]))))
    frames = sim.d.frames
    with pytest.raises(Refused, match="mirror image"):
        goto(sim, mirrored, paths, ref, px=(50.0, 50.0))
    assert sim.d.frames == frames and sim.d.legs == []


def test_after_the_scan_rotation_changed_since_calibration_the_map_is_turned(
    profile: Profile, paths: Paths, sim: SimColumn
) -> None:
    stop = StopSignal([paths.stop_file])
    cal = run_calibrate(sim, profile, paths, field_nm=5560.0, step_um=None, on_column=False, stop=stop)
    assert cal["status"] == "done", cal["reason"]
    assert cal["map"]["scan_rotation_deg"] == pytest.approx(0.0)
    sim.d.scan_rotation_rad = math.radians(35.0)  # as a C1A1 resets it, or an operator turns it
    ref = take_reference(sim, profile, paths)
    address = address_of_pixel(sim, ref, 150.0, 150.0)
    result = goto(sim, profile, paths, ref, px=(150.0, 150.0))
    assert result["status"] == "done", result["reason"]
    assert result["map"]["rotated_by_deg"] == pytest.approx(35.0)
    assert result["map"]["source"].startswith("calibrate")
    _arrived(sim, address, 45.0)
    assert result["rounds"] <= 2
    # A profile that does not turn a map asks for a calibration at the new rotation instead.
    still = replace(profile, map=replace(profile.map, rotate=False))
    with pytest.raises(Refused, match="calibrate at this rotation"):
        goto(sim, still, paths, ref, px=(150.0, 150.0))


def test_the_shipped_map_measured_at_minus_20_deg_drives_at_0(profile: Profile, paths: Paths, sim: SimColumn) -> None:
    ref = take_reference(sim, profile, paths)
    result = goto(sim, profile, paths, ref, px=(170.0, 30.0))
    assert result["status"] == "done", result["reason"]
    assert result["map"]["rotated_by_deg"] == pytest.approx(20.0)
    assert result["map"]["source"].startswith("profile")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda s: s.d.tilt_deg.__setitem__(0, 2.0), "alpha moved"),
        (lambda s: setattr(s.d, "scan_rotation_rad", math.radians(10.0)), "scan rotation moved"),
        (lambda s: setattr(s.d, "field_nm", 2780.0), "the field is 2780"),
    ],
)
def test_a_stale_reference_is_refused_before_any_frame_or_move(
    profile: Profile, paths: Paths, sim: SimColumn, change, match: str
) -> None:
    ref = take_reference(sim, profile, paths)
    change(sim)
    frames = sim.d.frames
    with pytest.raises(Refused, match=match):
        goto(sim, profile, paths, ref, px=(60.0, 60.0))
    assert sim.d.frames == frames and sim.d.legs == []


def test_a_reference_out_of_view_is_refused(profile: Profile, paths: Paths, sim: SimColumn) -> None:
    ref = take_reference(sim, profile, paths)
    sim.move_stage(6.0, 0.0)
    with pytest.raises(Refused, match="out of view"):
        goto(sim, profile, paths, ref, px=(96.0, 96.0))


def test_a_stage_moved_a_little_since_the_reference_is_found_by_the_first_frame(
    profile: Profile, paths: Paths, sim: SimColumn
) -> None:
    ref = take_reference(sim, profile, paths)
    address = address_of_pixel(sim, ref, 60.0, 120.0)
    sim.move_stage(0.8, -0.6)  # someone moved it since; the read-back is not trusted for where it went
    result = goto(sim, profile, paths, ref, px=(60.0, 120.0))
    assert result["status"] == "done", result["reason"]
    _arrived(sim, address, 45.0)


@pytest.mark.parametrize("pixel", [(2.0, 96.0), (96.0, 188.0)])
def test_a_target_near_the_references_edge_is_refused(
    profile: Profile, paths: Paths, sim: SimColumn, pixel
) -> None:
    ref = take_reference(sim, profile, paths)
    with pytest.raises(Refused, match="verifies only within"):
        goto(sim, profile, paths, ref, px=pixel)
    with pytest.raises(Refused, match="outside"):
        goto(sim, profile, paths, ref, px=(500.0, 10.0))


def test_a_long_way_goes_in_capped_moves(profile: Profile, paths: Paths) -> None:
    small_cap = replace(profile, goto=replace(profile.goto, max_move_um=2.0))
    sim = SimColumn(seed=5)
    ref = take_reference(sim, small_cap, paths)
    address = address_of_pixel(sim, ref, 170.0, 170.0)
    result = goto(sim, small_cap, paths, ref, px=(170.0, 170.0))
    assert result["status"] == "done", result["reason"]
    assert result["rounds"] >= 2 and result["moves"][0]["shortened_to_the_cap"] is True
    assert all(max(abs(a), abs(b)) <= 2.0 + 1e-9 for a, b in sim.d.legs)
    _arrived(sim, address, 45.0)


def test_frames_with_no_structure_after_a_move_stop_the_run(profile: Profile, paths: Paths, sim: SimColumn) -> None:
    """Vacuum, or the column valves closed: no more moves."""
    ref = take_reference(sim, profile, paths)

    def valves_close(column: SimColumn) -> None:
        column.s = replace(column.s, valves="Closed")

    sim.on_move = valves_close
    result = goto(sim, profile, paths, ref, px=(40.0, 150.0))
    assert result["status"] == "failed" and "no structure" in result["reason"]
    assert len(sim.d.legs) == 2  # the preload, then nothing: the first frame already saw no beam


def test_a_lattice_alone_is_refused_rather_than_misread(profile: Profile, paths: Paths) -> None:
    # 52 px a period at 192 px: large-scale contrast enough to pass for structure, and nothing else.
    sim = SimColumn(scenario_with(Scenario(), {"featureless": True, "lattice_nm": 1500.0}), seed=1)
    ref = take_reference(sim, profile, paths)
    result = goto(sim, profile, paths, ref, px=(120.0, 80.0))
    assert result["status"] == "failed" and "two ways" in result["reason"]
    assert result["rounds"] == 0  # refused on the first frame, before any move


def test_a_featureless_reference_is_refused(profile: Profile, paths: Paths) -> None:
    sim = SimColumn(scenario_with(Scenario(), {"featureless": True}), seed=1)
    ref = take_reference(sim, profile, paths)
    with pytest.raises(Refused, match="nothing to register on"):
        goto(sim, profile, paths, ref, px=(100.0, 100.0))


def test_a_stop_file_refuses_and_a_stop_during_a_move_ends_the_run(
    profile: Profile, paths: Paths, sim: SimColumn
) -> None:
    ref = take_reference(sim, profile, paths)
    paths.stop_file.write_text("", encoding="utf-8")
    with pytest.raises(Refused, match="stop file"):
        goto(sim, profile, paths, ref, px=(40.0, 40.0))
    paths.stop_file.unlink()
    stop = StopSignal([paths.stop_file])
    moves = []

    def press_stop(column: SimColumn) -> None:
        moves.append(1)
        if len(moves) == 3:  # during the first move proper, after the preload
            stop.request("the operator's stop")

    sim.on_move = press_stop
    result = goto(sim, profile, paths, ref, px=(40.0, 40.0), stop=stop)
    assert result["status"] == "stopped"
    assert result["stands"]["beam_closed"] is True and sim.d.blanked is True
    assert "cannot stop a stage move" in result["stands"]["note"]
    assert len(sim.d.legs) == 3  # the leg in progress finished; nothing more went out
    assert any(e["event"] == "stop" for e in events(result))


def test_a_blanker_that_does_not_close_ends_the_run_in_capitals(profile: Profile, paths: Paths) -> None:
    sim = SimColumn(seed=1)
    ref = take_reference(sim, profile, paths)
    sim.s = replace(sim.s, blanker_stuck=True)
    result = goto(sim, profile, paths, ref, px=(60.0, 60.0))
    assert result["status"] == "failed" and "THE BEAM MAY BE OPEN" in result["reason"]
    assert result["stands"]["beam_closed"] is False


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"tilt_deg": (36.0, 0.0)}, "past the bound"),
        ({"travel_um": 0.0}, "travel"),
        ({"valves": "Closed"}, "column valves"),
        ({"mode": "Tem"}, "STEM"),
    ],
)
def test_what_the_column_must_be_is_refused_before_dose(
    profile: Profile, paths: Paths, changes: dict, match: str
) -> None:
    sim = SimColumn(seed=1)
    ref = take_reference(sim, profile, paths)
    sim.s = scenario_with(sim.s, changes)
    if "tilt_deg" in changes:
        sim.d.tilt_deg = list(changes["tilt_deg"])
    frames = sim.d.frames
    with pytest.raises(Refused, match=match):
        goto(sim, profile, paths, ref, px=(60.0, 60.0))
    assert sim.d.frames == frames and sim.d.legs == []


def test_a_move_the_read_back_does_not_show_ends_the_run(profile: Profile, paths: Paths, sim: SimColumn) -> None:
    ref = take_reference(sim, profile, paths)
    real_move = sim.move_stage

    def half(dx: float, dy: float) -> None:
        real_move(dx, dy)
        sim.d.read_um[0] -= 0.5 * dx  # the drive reads back half of what was sent

    sim.move_stage = half  # type: ignore[method-assign]
    result = goto(sim, profile, paths, ref, px=(40.0, 60.0))
    assert result["status"] == "failed" and "did not go out as sent" in result["reason"]


def test_the_height_change_at_a_tilt_is_reported_and_not_fixed(profile: Profile, paths: Paths) -> None:
    sim = SimColumn(scenario_with(Scenario(), {"tilt_deg": (9.0, -6.4)}), seed=2)
    ref = take_reference(sim, profile, paths)
    result = goto(sim, profile, paths, ref, px=(40.0, 170.0))
    assert result["status"] == "done", result["reason"]
    stands = result["stands"]
    dx, dy = stands["stage_moved_um"]
    expected = abs(dy * math.tan(math.radians(9.0))) + abs(dx * math.tan(math.radians(6.4)))
    assert stands["height_change_up_to_nm"] == pytest.approx(expected * 1e3)
    assert "Nothing here refocuses" in stands["focus"]
    assert abs(sim.d.height_um) * 1e3 <= stands["height_change_up_to_nm"] + 1.0


def test_the_record_says_what_each_round_saw(profile: Profile, paths: Paths, sim: SimColumn) -> None:
    ref = take_reference(sim, profile, paths)
    result = goto(sim, profile, paths, ref, px=(150.0, 40.0))
    names = [e["event"] for e in events(result)]
    assert names[0] == "start" and names[-1] == "end"
    assert {"frame", "stage", "where", "round"} <= set(names)
    end = events(result)[-1]
    assert end["status"] == "done" and end["stands"]["beam_closed"] is True
    assert Path(result["reference"]).exists()
