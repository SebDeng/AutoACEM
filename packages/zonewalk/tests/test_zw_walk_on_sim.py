"""The whole walk on the simulator: what it does, what it books, and what it leaves."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from zonewalk.backends.sim import SimColumn
from zonewalk.driver import StopSignal
from zonewalk.geometry import frame_offset_nm
from zonewalk.session import Paths
from zw_helpers import SEED, drive, events, scenario


def _place(sim: SimColumn, park) -> np.ndarray:
    return frame_offset_nm(park, sim.scenario.field_nm) - np.array(sim.d.shift_nm)


def test_a_walk_reaches_the_bend_centre_and_leaves_the_probe_blanked_on_a_fresh_place(
    sim, profile, paths
) -> None:
    result = drive("walk", sim, profile, paths)
    assert result["status"] == "done", result["reason"]
    assert sim.d.blanked
    left = result["left"]
    assert left["blanked"] is True
    target = result["zone"]["target"]
    assert left["park"] == pytest.approx(target["park"])
    assert np.hypot(*(_place(sim, left["park"]) - np.array(sim.scenario.zero_nm))) < 100.0
    assert np.hypot(*sim.true_pole_mrad(_place(sim, left["park"]))) < 8.0
    # Off every look: the burn is not where the imaging will be.
    assert target["nearest_look_nm"] >= 25.0
    for entry in result["path"]:
        distance = np.array(entry["park"]) - np.array(target["park"])
        assert np.hypot(*distance) * sim.scenario.field_nm >= 24.9


def test_it_works_across_seeds_and_says_so_when_it_does_not(profile, tmp_path) -> None:
    done, looks = 0, []
    for seed in range(1, 11):
        sim = SimColumn(seed=seed)
        result = drive("walk", sim, profile, Paths(tmp_path / str(seed)))
        if result["status"] == "done":
            done += 1
            looks.append(result["dose"]["looks"])
            place = _place(sim, result["left"]["park"])
            assert np.hypot(*sim.true_pole_mrad(place)) < 8.0, seed
        else:
            assert result["status"] == "failed" and result["reason"], seed
        assert sim.d.blanked, seed
    assert done >= 8
    assert np.median(looks) <= 28


def test_no_place_is_looked_at_twice(sim, profile, paths) -> None:
    result = drive("walk", sim, profile, paths)
    parks = [tuple(np.round(entry["park"], 6)) for entry in result["path"]]
    assert len(parks) == len(set(parks))


def test_a_walk_starting_on_the_zone_scans_and_goes_no_further(profile, paths) -> None:
    start = (0.5 - 606.0 / 5560.0, 0.5 - 673.0 / 5560.0)  # the bend centre, in park axes
    sim = SimColumn(scenario(start_park=start), seed=SEED)
    result = drive("walk", sim, profile, paths)
    assert result["status"] == "done"
    assert result["path"][0]["verdict"] == "on_zone"
    assert "hunt_dx" not in [e.get("label") for e in events(result) if e["event"] == "look"]
    assert result["dose"]["looks"] <= 9


def test_the_books_hold_against_the_truth(sim, profile, paths) -> None:
    """Every second of open beam, booked: the simulator's own count against the driver's."""
    result = drive("walk", sim, profile, paths)
    assert result["dose"]["beam_open_s"] == pytest.approx(sim.open_seconds(), rel=1e-6)
    assert result["dose"]["looks"] == len(sim.d.open_at)
    looks = [e for e in events(result) if e["event"] == "look"]
    one = max(e["dose_e_per_a2"] for e in looks)
    assert result["dose"]["peak_e_per_a2"] == pytest.approx(max(e["dose_here"] for e in looks))
    assert one <= result["dose"]["peak_e_per_a2"] <= len(looks) * one


def test_each_look_opens_and_closes_the_beam_and_reads_it_back(sim, profile, paths) -> None:
    calls: list[str] = []
    blank, unblank, read = sim.blank, sim.unblank, sim.is_blanked
    sim.blank = lambda: (calls.append("blank"), blank())[1]  # type: ignore[method-assign]
    sim.unblank = lambda: (calls.append("unblank"), unblank())[1]  # type: ignore[method-assign]
    sim.is_blanked = lambda: (calls.append("read"), read())[1]  # type: ignore[method-assign]
    result = drive("look", sim, profile, paths)
    assert result["status"] == "done"
    k = calls.index("unblank")
    after = calls[k + 1 :]
    assert after.index("blank") < len(after) - 1 and "read" in after[after.index("blank") :]
    assert sim.d.blanked


def test_a_park_only_moves_with_the_beam_closed(sim, profile, paths) -> None:
    moves = []
    set_park = sim.set_park

    def watched(x: float, y: float) -> None:
        moves.append(sim.d.blanked)
        set_park(x, y)

    sim.set_park = watched  # type: ignore[method-assign]
    assert drive("walk", sim, profile, paths)["status"] == "done"
    assert moves and all(moves)


def test_a_look_says_where_the_zone_is_from_here(sim, profile, paths) -> None:
    result = drive("look", sim, profile, paths)
    assert result["status"] == "done"
    look = result["look"]
    assert look["verdict"] == "pole"
    assert look["pole_off_mrad"] == pytest.approx(np.hypot(*look["pole_mrad"]))
    assert look["pole_off_deg"] == pytest.approx(np.degrees(look["pole_off_mrad"] * 1e-3))
    assert "mrad" in result["reason"]


def test_a_plain_disc_is_not_the_zone(profile, paths) -> None:
    sim = SimColumn(scenario(vacuum_past_y_nm=-500.0), seed=SEED)
    look = drive("look", sim, profile, paths)
    assert look["status"] == "done" and look["look"]["verdict"] == "plain_disc"
    assert "no bands" in look["reason"]
    walked = drive("walk", sim, profile, paths)
    assert walked["status"] == "failed" and "no bands" in walked["reason"]


def test_a_plain_disc_offers_no_pole_to_walk_toward(profile, paths) -> None:
    sim = SimColumn(scenario(vacuum_past_y_nm=-500.0), seed=SEED)
    look = drive("look", sim, profile, paths)["look"]
    assert look["verdict"] == "plain_disc" and "pole_mrad" not in look


def test_a_walk_into_vacuum_loses_the_pole_and_says_so(profile, paths) -> None:
    sim = SimColumn(scenario(vacuum_past_y_nm=150.0), seed=SEED)
    result = drive("walk", sim, profile, paths)
    assert result["status"] == "failed"
    assert any(word in result["reason"] for word in ("pole", "star"))
    assert sim.d.blanked


def test_far_from_any_zone_it_fails_and_does_not_tilt(profile, paths) -> None:
    """A start from nowhere near a zone. Bands of other zones can pass for a fan, as they do on real frames, so
    it may walk a little. But it never calls that the zone, and a large tilt stays the operator's."""
    sim = SimColumn(scenario(zero_nm=(-6000.0, 6000.0), ripple_mrad=0.0), seed=SEED)
    result = drive("walk", sim, profile, paths)
    assert result["status"] == "failed"
    assert any(word in result["reason"] for word in ("no star", "no pole", "reach", "not on the zone"))
    assert result["dose"]["looks"] <= 1 + 2 + profile.walk.rounds + 2 * 8
    assert sim.d.blanked and sim.d.stage_moves == 0
    assert sim.d.tilt_deg == {"alpha": -4.18, "beta": -1.91}


def test_the_reach_stops_a_walk_that_keeps_going(sim, profile, paths) -> None:
    short = replace(profile, walk=replace(profile.walk, reach_nm=400.0))
    result = drive("walk", sim, short, paths)
    assert result["status"] == "failed"
    assert "reach" in result["reason"]
    start = np.array(sim.scenario.start_park)
    for entry in result["path"]:
        assert np.hypot(*(np.array(entry["park"]) - start)) * 5560.0 <= 400.0 + 1e-6
    # It left the probe on the last place it had settled on, blanked.
    assert sim.d.blanked
    assert result["left"]["park"] == pytest.approx(result["path"][-1]["park"], abs=0.1)


def test_the_walk_reports_the_bend_map_it_read(sim, profile, paths) -> None:
    result = drive("walk", sim, profile, paths)
    bend = result["bend"]
    assert bend["n"] >= 3
    assert len(bend["gradients_deg_per_um"]) == 2
    truth = np.linalg.svd(np.array(sim.scenario.jacobian), compute_uv=False) * 180.0 / np.pi
    assert bend["gradients_deg_per_um"][0] == pytest.approx(truth[0], rel=1.0)
    zero = np.array(bend["zero_park"])
    assert np.hypot(*(_place(sim, zero) - np.array(sim.scenario.zero_nm))) < 400.0


def test_it_never_tilts_or_moves_the_stage(sim, profile, paths) -> None:
    before = dict(sim.d.stage_um), dict(sim.d.tilt_deg)
    assert drive("walk", sim, profile, paths)["status"] == "done"
    assert (sim.d.stage_um, sim.d.tilt_deg) == before
    assert sim.d.stage_moves == 0


# -- the budget ------------------------------------------------------------------------------------


def test_a_budget_under_one_look_is_refused_before_any_dose(sim, profile, paths) -> None:
    from zonewalk.errors import Refused

    with pytest.raises(Refused, match="budget.*parked look|one parked look"):
        drive("walk", sim, profile, paths, budget=3000.0)
    assert sim.open_seconds() == 0.0
    assert not list(paths.root.glob("runs/*/*.jsonl"))


def test_at_a_low_current_the_same_budget_runs(sim, profile, paths) -> None:
    result = drive("look", sim, profile, paths, current_pa=1.0, budget=2e5)
    assert result["status"] == "done"


def test_a_second_look_at_one_place_is_refused_past_the_budget(sim, profile, paths) -> None:
    budget = 1.5 * 5.9e6
    first = drive("look", sim, profile, paths, budget=budget)
    assert first["status"] == "done"
    second = drive("look", sim, profile, paths, budget=budget)
    assert second["status"] == "refused"
    assert "already has" in second["reason"] and "budget" in second["reason"]
    assert second["dose"]["looks"] == 0
    assert sim.open_seconds() == pytest.approx(first["dose"]["beam_open_s"])


def test_the_budget_counts_earlier_runs_at_that_place(sim, profile, paths) -> None:
    drive("look", sim, profile, paths)
    again = drive("look", sim, profile, paths)
    assert again["left"]["dose_under_probe_e_per_a2"] == pytest.approx(
        2.0 * 5.88e6, rel=0.02
    )
    assert again["dose"]["peak_e_per_a2"] == pytest.approx(2.0 * 5.88e6, rel=0.02)


def test_the_stage_moving_between_runs_ends_the_ledgers_claim(sim, profile, paths) -> None:
    first = drive("look", sim, profile, paths)
    sim.d.stage_um["x"] += 25.0
    second = drive("look", sim, profile, paths)
    notes = [e["text"] for e in events(second) if e["event"] == "note"]
    assert any("elsewhere" in n for n in notes)
    assert second["dose"]["peak_e_per_a2"] == pytest.approx(first["dose"]["peak_e_per_a2"])


# -- when things go wrong --------------------------------------------------------------------------


def test_a_blanker_that_will_not_close_ends_the_run_in_capitals(sim, profile, paths) -> None:
    sim.on_look = lambda s: setattr(s, "blanker_stuck", True)
    result = drive("walk", sim, profile, paths)
    assert result["status"] == "failed"
    assert "THE BEAM MAY BE OPEN" in result["reason"]
    assert result["left"]["blanked"] is False
    assert result["dose"]["looks"] == 1  # it landed, whatever else went wrong
    assert result["dose"]["beam_open_s"] > 0.0


def test_a_frozen_camera_is_caught(sim, profile, paths) -> None:
    sim.frozen_camera = True
    result = drive("walk", sim, profile, paths)
    assert result["status"] == "failed"
    assert "did not change" in result["reason"]
    assert result["dose"]["looks"] == 2
    assert sim.d.blanked


def test_a_dark_camera_ends_the_walk_at_its_first_look(sim, profile, paths) -> None:
    sim.camera_dark = True
    result = drive("walk", sim, profile, paths)
    assert result["status"] == "failed"
    assert "nothing" in result["reason"]
    assert result["dose"]["looks"] == 1


def test_a_failing_camera_closes_the_beam_and_books_the_dose(sim, profile, paths) -> None:
    sim.camera_fails = OSError("the screenshot helper went away")
    result = drive("look", sim, profile, paths)
    assert result["status"] == "failed"
    assert "screenshot helper" in result["reason"]
    assert sim.d.blanked
    assert result["dose"]["looks"] == 1
    assert result["dose"]["beam_open_s"] > 0.0


def test_a_camera_that_hangs_is_cut_off_by_the_watchdog(sim, profile, paths) -> None:
    import threading

    released = threading.Event()

    def hang(s: SimColumn) -> None:
        s.d.now += profile.look.max_open_s + 1.0
        assert not released.wait(0.0)
        for _ in range(100):
            if s.d.blanked:
                return
            threading.Event().wait(0.02)

    sim.on_look = hang
    result = drive("look", sim, profile, paths)
    assert result["status"] == "failed"
    assert "watcher closed it" in result["reason"]
    assert sim.d.blanked


def test_the_wrong_camera_length_is_caught(sim, profile, paths) -> None:
    other = replace(profile, camera=replace(profile.camera, alpha_mrad=21.0))
    result = drive("look", sim, other, paths)
    assert result["status"] == "failed"
    assert "camera length" in result["reason"]


# -- stopping --------------------------------------------------------------------------------------


def test_a_stop_file_during_a_walk_ends_it_with_nothing_more_sent(sim, profile, paths) -> None:
    n = {"looks": 0}

    def after_three(s: SimColumn) -> None:
        n["looks"] += 1
        if n["looks"] == 3:
            paths.stop_file.parent.mkdir(parents=True, exist_ok=True)
            paths.stop_file.write_text("stop", encoding="utf-8")

    sim.on_look = after_three
    parked_at_stop = []
    set_park = sim.set_park
    sim.set_park = lambda x, y: (parked_at_stop.append((x, y)), set_park(x, y))[1]  # type: ignore[method-assign]
    result = drive("walk", sim, profile, paths)
    assert result["status"] == "stopped"
    assert "stop file" in result["reason"]
    assert result["dose"]["looks"] == 3
    assert sim.d.blanked
    assert len(parked_at_stop) == 3  # one for each look; nothing after the stop
    recorded = events(result)
    assert recorded[-1]["event"] == "end"
    assert recorded[-1]["left"]["blanked"] is True
    assert any(e["event"] == "stop" for e in recorded)


def test_a_stop_file_standing_is_refused_before_any_dose(sim, profile, paths) -> None:
    from zonewalk.errors import Refused

    paths.stop_file.parent.mkdir(parents=True, exist_ok=True)
    paths.stop_file.write_text("", encoding="utf-8")
    with pytest.raises(Refused, match="stop file"):
        drive("look", sim, profile, paths)
    assert sim.open_seconds() == 0.0


def test_a_requested_stop_blanks_even_with_the_camera_call_in_flight(sim, profile, paths) -> None:
    stop = StopSignal()
    seen = {}

    def press(s: SimColumn) -> None:
        stop.request("Ctrl-C")
        for _ in range(200):
            if s.d.blanked:
                break
            threading_wait(0.01)
        seen["blanked_during"] = s.d.blanked

    sim.on_look = press
    result = drive("look", sim, profile, paths, stop=stop)
    assert result["status"] == "stopped"
    assert seen["blanked_during"] is True


def threading_wait(seconds: float) -> None:
    import time

    time.sleep(seconds)


# -- the record ------------------------------------------------------------------------------------


def test_the_record_begins_with_its_rules_and_ends_with_what_stands(sim, profile, paths) -> None:
    result = drive("walk", sim, profile, paths)
    recorded = events(result)
    first, last = recorded[0], recorded[-1]
    assert first["event"] == "start"
    assert first["profile"]["walk"]["reach_nm"] == profile.walk.reach_nm
    assert first["config"]["current_pa"] == 74.0
    assert first["config"]["budget_e_per_a2"] == 1e9
    assert last["event"] == "end"
    left = last["left"]
    assert set(left) >= {"park", "stage_um", "tilt_deg", "blanked", "field_nm"}
    assert left["stage_um"] == sim.d.stage_um
    assert left["park"] == pytest.approx(sim.d.park)
    kinds = {e["event"] for e in recorded}
    assert {"state", "look", "park"} <= kinds


def test_a_failed_run_has_a_record_and_a_run_refused_before_it_began_does_not(sim, profile, paths) -> None:
    from zonewalk.errors import Refused

    with pytest.raises(Refused):
        drive("walk", sim, profile, paths, budget=1.0)
    assert not list(paths.root.glob("runs/*/*.jsonl"))
    sim.camera_dark = True
    failed = drive("walk", sim, profile, paths)
    assert events(failed)[-1]["status"] == "failed"
