"""The tool's whole logic, on the simulator. What the simulator cannot show is in ``backends/sim.py``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from stemfocus.backends.sim import SimColumn
from stemfocus.driver import StopSignal
from stemfocus.profile import Profile
from stemfocus.record import read_events, summary
from stemfocus.session import worst_case_dose, worst_case_frames

UM, NM = 1e-6, 1e-9


@pytest.mark.parametrize(
    ("z_um", "objective_nm"),
    [(-2.0, 0.0), (-1.2, 120.0), (-0.5, -300.0), (0.0, 450.0), (0.6, 50.0), (1.5, -100.0)],
)
def test_a_run_ends_near_focus_from_up_to_2_um_off(run_sim, z_um: float, objective_nm: float) -> None:
    result, column = run_sim(z_m=z_um * UM, objective_m=objective_nm * NM)
    assert result["status"] == "done", result["reason"]
    assert result["near_focus"] is True
    assert abs(column.displayed_offset_m()) < 15 * NM
    assert result["stands"]["near_focus"] is True
    assert result["stands"]["objective_m"] == pytest.approx(column.objective)


def test_a_normal_run_is_eleven_frames_and_says_so(run_sim, sim_profile: Profile) -> None:
    result, column = run_sim(z_m=-1.2 * UM)
    assert result["stands"]["frames"] == column.frames_taken == 11
    assert result["walked"] is False
    assert result["stands"]["dose_e_per_a2"] == pytest.approx(166, abs=2)
    assert column.field == pytest.approx(sim_profile.end_field_m)


def test_both_rulers_are_reported_and_the_sweep_has_the_last_word(run_sim) -> None:
    result, column = run_sim(z_m=-1.2 * UM)
    assert result["objective_m"] == pytest.approx(column.objective)
    assert result["rulers_differ_m"] == pytest.approx(
        abs(result["rings_objective_m"] - result["objective_m"])
    )
    assert result["rulers_differ_m"] < 15 * NM


def test_every_z_move_ends_upward_so_the_height_is_the_one_it_read(run_sim) -> None:
    _, column = run_sim(z_m=1.5 * UM)
    # At the top of the backlash band: the last move came up, from far enough below.
    assert column.z == pytest.approx(column._top)
    moves = column.z_moves
    assert moves[-2] < moves[-1]
    assert moves[-1] - moves[-2] >= column.s.backlash_m


def test_without_the_approach_the_backlash_would_cost_the_focus(base_scenario) -> None:
    """The reason the approach exists: the height does not follow a small move up from above."""
    column = SimColumn(base_scenario, seed=1)
    column.move_z_by(-2.0 * UM)
    height_after_down = column._top
    column.move_z_by(0.5 * UM)
    assert column._top == height_after_down


def test_from_fine_never_moves_z(run_sim) -> None:
    result, column = run_sim(start="fine", z_m=0.0, objective_m=120 * NM)
    assert result["status"] == "done", result["reason"]
    assert column.z_moves == []
    assert column.frames_taken == 7
    assert abs(column.displayed_offset_m()) < 15 * NM


def test_from_medium_skips_the_coarse_pair(run_sim) -> None:
    result, column = run_sim(start="medium", z_m=-0.5 * UM)
    assert result["status"] == "done"
    assert column.frames_taken == 9
    pairs = [p["stage"] for p in summary(Path(result["record"]))["pairs"]]
    assert pairs == ["medium", "fine"]


def test_from_fine_refuses_to_go_past_the_objective_limit(run_sim, sim_profile: Profile) -> None:
    """Beyond +-500 nm the height is corrected by Z, and this run was told not to."""
    # Focus needs the objective at about +577 nm; it starts near that, at the limit.
    result, column = run_sim(start="fine", z_m=1.0 * UM, objective_m=480 * NM)
    assert result["status"] == "failed"
    limit = sim_profile.policy.objective_limit_m
    assert all(abs(w) <= limit + 1e-15 for w in column.objective_writes)
    assert "corrected by Z" in result["reason"]
    assert result["stands"]["near_focus"] is False


def test_the_objective_never_leaves_its_limit_whatever_the_run_does(run_sim, sim_profile) -> None:
    for z_um in (-3.0, 3.0):
        _, column = run_sim(z_m=z_um * UM, objective_m=0.0, seed=3)
        assert all(abs(w) <= sim_profile.policy.objective_limit_m + 1e-15 for w in column.objective_writes)


def test_z_never_leaves_its_window(run_sim, sim_profile: Profile) -> None:
    for z_um in (-3.0, 3.0):
        _, column = run_sim(z_m=z_um * UM, seed=3)
        window = sim_profile.policy.z_window_m
        assert all(abs(z - z_um * UM) <= window + 1e-12 for z in column.z_moves)


def test_when_a_z_pair_cannot_say_the_walk_finds_the_height(run_sim, monkeypatch) -> None:
    from stemfocus import plan

    real, calls = plan.pair_offset, {"n": 0}

    def on_the_end_once(*args, **kwargs):
        estimate = real(*args, **kwargs)
        calls["n"] += 1
        return replace(estimate, at_edge=True) if calls["n"] == 1 else estimate

    monkeypatch.setattr(plan, "pair_offset", on_the_end_once)
    result, column = run_sim(z_m=-2.0 * UM)
    assert result["status"] == "done", result["reason"]
    assert result["walked"] is True
    assert "end of its search" in summary(Path(result["record"]))["fallback"]
    assert abs(column.displayed_offset_m()) < 15 * NM


def test_when_focus_is_too_near_the_window_to_land_on_the_walk_still_gets_there(run_sim) -> None:
    result, column = run_sim(z_m=2.0 * UM, seed=1)
    assert result["status"] == "done", result["reason"]
    assert result["walked"] is True
    assert abs(column.displayed_offset_m()) < 15 * NM


def test_a_peak_on_the_end_of_the_walks_reach_says_so_and_a_new_run_can_reach_it(run_sim) -> None:
    # The window reaches down to -0.1 um and focus is at 0: the walk's first frame is its best.
    result, column = run_sim(z_m=2.2 * UM, seed=1)
    if result["status"] == "failed":
        assert "end of its reach" in result["reason"]
    else:
        assert abs(column.displayed_offset_m()) < 15 * NM


def test_z_calibrations_too_small_cost_frames_and_the_next_stages_take_it_back(
    run_sim, sim_profile: Profile
) -> None:
    wrong = replace(
        sim_profile,
        coarse=replace(sim_profile.coarse, slope=sim_profile.coarse.slope * 3.0),
        medium=replace(sim_profile.medium, slope=sim_profile.medium.slope * 3.0),
    )
    result, column = run_sim(z_m=-1.5 * UM, profile=wrong)
    assert result["status"] == "done", result["reason"]
    assert abs(column.displayed_offset_m()) < 15 * NM


def test_z_calibrations_that_overshoot_cost_a_walk_and_not_a_false_claim(
    run_sim, sim_profile: Profile
) -> None:
    """A pair that lies moves the height to the wrong place. Only a sweep's peak can claim focus."""
    wrong = replace(
        sim_profile,
        coarse=replace(sim_profile.coarse, slope=sim_profile.coarse.slope * 0.25),
        medium=replace(sim_profile.medium, slope=sim_profile.medium.slope * 0.25),
    )
    result, column = run_sim(z_m=-1.5 * UM, profile=wrong)
    assert result["status"] == "done", result["reason"]
    assert result["walked"] is True
    assert column.frames_taken > 11
    assert abs(column.displayed_offset_m()) < 15 * NM


def test_a_wrong_objective_calibration_is_caught_by_the_sweep(run_sim, sim_profile: Profile) -> None:
    """The second opinion: the sweep shares no number with the rings."""
    wrong = replace(sim_profile, fine=replace(sim_profile.fine, slope=sim_profile.fine.slope * 1.4))
    result, column = run_sim(start="fine", z_m=0.0, objective_m=150 * NM, profile=wrong)
    assert result["status"] == "done", result["reason"]
    assert result["rulers_differ_m"] > 15 * NM
    assert abs(column.displayed_offset_m()) < 15 * NM


def test_a_pair_that_lands_off_the_texture_costs_one_more_pair(run_sim, monkeypatch) -> None:
    from stemfocus import plan

    real, calls = plan.pair_offset, {"n": 0}

    def wrong_once(*args, **kwargs):
        estimate = real(*args, **kwargs)
        calls["n"] += 1
        return replace(estimate, offset_m=estimate.offset_m + 350 * NM) if calls["n"] == 1 else estimate

    monkeypatch.setattr(plan, "pair_offset", wrong_once)
    result, column = run_sim(start="fine", z_m=0.0, objective_m=100 * NM)
    assert result["status"] == "done", result["reason"]
    assert calls["n"] == 2
    assert column.frames_taken == 10  # a pair, a look, a pair, a look, four more of the sweep
    assert result["walked"] is False
    assert abs(column.displayed_offset_m()) < 15 * NM


def test_a_walk_stops_when_it_has_passed_a_peak() -> None:
    from stemfocus.plan import _walk_passed_a_peak as passed

    assert not passed([1.0, 1.0, 1.0], 1.5)
    assert not passed([1.0, 1.0, 1.1, 1.0, 1.0], 1.5)  # no real peak
    assert not passed([1.0, 1.0, 3.0, 2.5], 1.5)  # not past it yet
    assert passed([1.0, 1.0, 3.0, 1.2, 1.1], 1.5)
    assert not passed([1.0, float("nan"), 3.0, 1.2, 1.1], 1.5)  # a frame it could not score


def test_a_featureless_view_ends_with_no_claim(run_sim, sim_profile: Profile) -> None:
    result, column = run_sim(z_m=0.0, featureless=True)
    assert result["status"] == "failed"
    assert "nothing to focus" in result["reason"]
    assert result["stands"]["near_focus"] is False
    assert "no focus is claimed" in result["stands"]["holds"]
    assert column.frames_taken <= sim_profile.policy.max_frames
    assert column.blanked is True


def test_focus_too_far_for_the_window_ends_with_no_claim(run_sim) -> None:
    result, column = run_sim(z_m=8.0 * UM)
    assert result["status"] == "failed"
    assert result["stands"]["near_focus"] is False
    assert column.blanked is True


def test_a_saturated_frame_ends_the_run_at_once(run_sim) -> None:
    result, column = run_sim(z_m=-1.0 * UM, saturate=0.45)
    assert result["status"] == "failed"
    assert "saturated" in result["reason"] and "gain" in result["reason"]
    assert column.frames_taken == 1


# -- the beam -------------------------------------------------------------------------------------


def test_the_beam_is_closed_and_checked_after_every_frame(run_sim) -> None:
    result, column = run_sim(z_m=-1.2 * UM)
    # The simulator's frames leave it open, as AutoScript's do: every one was found open and closed.
    assert column.open_after_frame == column.frames_taken
    assert result["stands"]["beam_found_open_after_frames"] == column.frames_taken
    assert result["stands"]["beam_closed"] is True
    assert column.blanked is True
    frames = [e for e in read_events(Path(result["record"])) if e["event"] == "frame"]
    assert all(f["beam_found_open"] for f in frames)


def test_a_blanker_that_will_not_close_ends_the_run_after_one_frame(run_sim) -> None:
    result, column = run_sim(z_m=-1.0 * UM, blanker_stuck=True)
    assert result["status"] == "failed"
    assert "BEAM MAY BE OPEN" in result["reason"] or "blanker did not close" in result["reason"]
    assert column.frames_taken == 1
    assert result["stands"]["beam_closed"] is False


def test_a_frame_that_fails_still_leaves_the_beam_closed(run_sim) -> None:
    result, column = run_sim(z_m=-1.0 * UM, frame_fails=True)
    assert result["status"] == "failed"
    assert "simulated frame failed" in result["reason"]
    assert column.blanked is True


def test_a_beam_found_open_before_a_run_is_closed_first(sim_profile, base_scenario) -> None:
    from stemfocus.driver import Driver
    from stemfocus.plan import focus_plan

    column = SimColumn(base_scenario, seed=1)
    column.blanked = False
    states: list[bool] = []
    real = column.frame

    def frame(*args):
        states.append(column.blanked)
        return real(*args)

    column.frame = frame
    Driver(column, sim_profile).run(focus_plan(sim_profile, "fine"), {})
    assert states and all(states)


# -- writes that do not take ----------------------------------------------------------------------


def test_an_objective_that_ignores_a_write_ends_the_run(run_sim) -> None:
    result, column = run_sim(z_m=0.0, objective_m=120 * NM, objective_stuck=True)
    assert result["status"] == "failed"
    assert "objective reads" in result["reason"]
    assert column.frames_taken == 0


def test_a_z_that_ignores_a_move_ends_the_run_before_a_frame(run_sim) -> None:
    result, column = run_sim(z_m=-1.0 * UM, z_stuck=True)
    assert result["status"] == "failed"
    assert "did not land" in result["reason"]
    assert column.frames_taken == 0


# -- budgets --------------------------------------------------------------------------------------


def test_the_frame_budget_stops_a_run_before_the_frame(run_sim, sim_profile: Profile) -> None:
    tight = replace(sim_profile, policy=replace(sim_profile.policy, max_frames=3))
    # Its worst case is over the budget, so it never starts.
    result, column = run_sim(z_m=-1.0 * UM, profile=tight)
    assert result["status"] == "refused"
    assert "frame budget" in result["reason"]
    assert column.frames_taken == 0


def test_the_dose_budget_is_checked_before_a_run_and_before_each_frame(run_sim, sim_profile) -> None:
    worst = worst_case_dose(sim_profile)
    assert worst is not None and worst == pytest.approx(820, abs=30)
    assert len(worst_case_frames(sim_profile)) <= sim_profile.policy.max_frames
    small = replace(sim_profile, policy=replace(sim_profile.policy, max_run_dose_e_per_a2=100.0))
    result, column = run_sim(z_m=-1.0 * UM, profile=small)
    assert result["status"] == "refused"
    assert "dose budget" in result["reason"]
    assert column.frames_taken == 0


# -- the stop -------------------------------------------------------------------------------------


def test_a_stop_file_already_there_refuses_before_any_dose(run_sim, tmp_path: Path) -> None:
    flag = tmp_path / "STOP"
    flag.write_text("", encoding="utf-8")
    result, column = run_sim(z_m=-1.0 * UM, stop=StopSignal(flag))
    assert result["status"] == "refused"
    assert "stop file" in result["reason"]
    assert column.frames_taken == 0 and column.z_moves == [] and column.objective_writes == []


def test_a_stop_during_a_frame_ends_the_run_and_nothing_more_moves(run_sim, tmp_path: Path) -> None:
    flag = tmp_path / "STOP"
    seen: dict[str, object] = {}

    def on_frame(column: SimColumn) -> None:
        if column.frames_taken == 3:
            flag.write_text("", encoding="utf-8")
            seen["z"], seen["objective"] = column.z, column.objective

    result, column = run_sim(z_m=-1.0 * UM, stop=StopSignal(flag), on_frame=on_frame)
    assert result["status"] == "stopped"
    assert column.frames_taken == 3
    assert column.z == seen["z"] and column.objective == seen["objective"]
    assert column.blanked is True
    assert result["stands"]["beam_closed"] is True
    assert result["stands"]["near_focus"] is False
    events = read_events(Path(result["record"]))
    assert events[-1]["event"] == "end"


def test_a_stop_during_the_settle_after_a_z_move_is_seen(sim_profile, base_scenario) -> None:
    from stemfocus.driver import Driver
    from stemfocus.plan import focus_plan

    stop = StopSignal()
    column = SimColumn(base_scenario, seed=1)
    real = column.wait

    def wait(seconds: float) -> None:
        stop.request("during the settle")
        real(seconds)

    column.wait = wait
    result = Driver(column, sim_profile, stop=stop).run(focus_plan(sim_profile), {})
    assert result["status"] == "stopped"
    assert column.frames_taken == 0


def test_a_stop_during_a_frame_is_seen_when_the_frame_ends(run_sim) -> None:
    stop = StopSignal()

    def on_frame(column: SimColumn) -> None:
        stop.request("the operator")

    result, column = run_sim(z_m=-1.0 * UM, stop=stop, on_frame=on_frame)
    assert result["status"] == "stopped" and column.frames_taken == 1


def test_a_second_driver_on_the_same_column_is_refused(run_sim, tmp_path: Path) -> None:
    from stemfocus.session import DriverLock

    with DriverLock(tmp_path / "sim" / "driver.lock"):
        result, column = run_sim(z_m=-1.0 * UM)
    assert result["status"] == "refused"
    assert "another process" in result["reason"]
    assert column.frames_taken == 0


# -- the record -----------------------------------------------------------------------------------


def test_the_record_starts_with_its_rules_and_ends_with_what_stands(run_sim) -> None:
    result, column = run_sim(z_m=-1.2 * UM)
    events = read_events(Path(result["record"]))
    first, last = events[0], events[-1]
    assert first["event"] == "start" and first["profile"]["fine"]["slope"] == 0.0407
    assert last["event"] == "end" and last["status"] == "done"
    stands = last["stands"]
    assert stands["objective_m"] == pytest.approx(column.objective)
    assert stands["z_m"] == pytest.approx(column.z)
    assert stands["field_m"] == pytest.approx(column.field)
    assert stands["started_at"]["z_m"] == pytest.approx(-1.2 * UM)
    assert "bent crystal" in stands["holds"]
    writes = [e for e in events if e["event"] == "write"]
    assert any(w["axis"] == "z" for w in writes) and any(w["axis"] == "objective" for w in writes)


def test_a_refused_run_has_a_record_too(run_sim, tmp_path: Path) -> None:
    flag = tmp_path / "STOP"
    flag.write_text("", encoding="utf-8")
    result, _ = run_sim(z_m=0.0, stop=StopSignal(flag))
    events = read_events(Path(result["record"]))
    assert [e["event"] for e in events] == ["start", "end"]
    assert events[-1]["stands"]["frames"] == 0


def test_a_run_keeps_its_frames_beside_its_record(run_sim) -> None:
    result, column = run_sim(z_m=0.0, start="fine", objective_m=50 * NM, keep_frames=True)
    folder = Path(result["record"]).with_suffix("")
    saved = sorted(folder.glob("*.npy"))
    assert len(saved) == column.frames_taken
    assert np.load(saved[0]).shape == (1024, 1024)


def test_a_record_that_cannot_be_written_ends_the_run(run_sim, sim_profile, tmp_path: Path) -> None:
    from stemfocus.backends.sim import Scenario, scenario_with
    from stemfocus.driver import Driver
    from stemfocus.plan import focus_plan

    def broken(_: dict) -> None:
        raise OSError("the disk is full")

    column = SimColumn(scenario_with(Scenario.load("sim_pt_cap")[0], {"z_focus_m": 0.0}), seed=1)
    driver = Driver(column, sim_profile, sinks=[broken])
    result = driver.run(focus_plan(sim_profile), {})
    assert result["status"] == "failed" and "could not be written" in result["reason"]
    assert column.blanked is True
