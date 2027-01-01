"""The tilt to the zone on the simulator: what it sends, in what order, what it spends, and what it leaves.

The simulator draws a [001] star on a raw FluCam look, moving with the true tilt through a known map, with beta
backlash on a reversal, the height moving 5 um per degree of beta, and the field moving sideways with it.
"""

from __future__ import annotations

import numpy as np
import pytest

from zonewalk.backends.sim import SimColumn
from zonewalk.driver import StopSignal
from zonewalk.errors import Refused
from zonewalk.geometry import frame_offset_nm
from zonewalk.session import Paths
from zw_helpers import SEED, drive, events, scenario

#: The scenario: the star 9 deg off at alpha 1, beta 0; the zone at alpha 6.9, beta -6.4.
NIGHT = {"start_tilt_deg": (1.0, 0.0), "zone_tilt_deg": (6.9, -6.4)}


def _sim(**changes) -> SimColumn:
    return SimColumn(scenario(**{**NIGHT, **changes}), seed=SEED)


@pytest.fixture(scope="module")
def shared_run(tmp_path_factory, profile):
    """One run from 9 deg off, shared by the tests that only read what it did."""
    sim = _sim()
    calls: list[tuple[float | None, float | None]] = []
    tilt = sim.tilt

    def watched(alpha_deg=None, beta_deg=None):
        calls.append((alpha_deg, beta_deg))
        tilt(alpha_deg=alpha_deg, beta_deg=beta_deg)

    sim.tilt = watched  # type: ignore[method-assign]
    paths = Paths(tmp_path_factory.mktemp("shared") / "state")
    result = drive("tilt", sim, profile, paths)
    return sim, result, calls, paths


def test_from_9_degrees_off_it_reaches_the_zone_in_a_few_looks(shared_run, profile) -> None:
    sim, result, _, _ = shared_run
    assert result["status"] == "done", result["reason"]
    assert np.hypot(*sim.true_pole_px()) <= 10.0  # 0.25 deg at 41 px/deg
    assert result["remaining_deg"] <= profile.tilt.tol_deg
    assert result["dose"]["looks"] <= 6  # one first look, one after each step
    assert len(result["steps"]) <= 5
    assert not [e for e in result["path"] if e["label"].startswith("tilt_test")]  # the profile's map sufficed
    assert result["map"]["from"] == "profile, corrected"


def test_it_leaves_the_beam_blanked_the_haadf_in_and_z_in_focus(shared_run) -> None:
    sim, result, _, _ = shared_run
    assert sim.d.blanked and result["left"]["blanked"] is True
    assert sim.d.haadf_in and result["left"]["haadf_inserted"] is True
    assert abs(sim.defocus_um()) < 1.0  # the height moved ~30 um with beta
    # The probe is back over the place it started on: the stage brought the field back, the park the rest.
    field = sim.scenario.field_nm
    now = frame_offset_nm(result["left"]["park"], field) - np.array(sim.d.shift_nm)
    then = frame_offset_nm(sim.scenario.start_park, field)
    assert np.hypot(*(now - then)) < 60.0  # the simulator drifts 2 nm/min


def test_tilts_go_alpha_then_beta_never_together_and_within_the_cap(shared_run, profile) -> None:
    _, result, calls, _ = shared_run
    assert calls and all((a is None) != (b is None) for a, b in calls)
    tilts = [e for e in events(result) if e["event"] == "tilt"]
    assert len(tilts) == len(calls) == result["tilt_moves"]
    for step in result["tilts"]:
        assert max(abs(v) for v in step["sent_deg"]) <= profile.tilt.max_step_deg + 1e-9
    # Within each step, alpha goes first.
    whys = [(e["why"], e["axis"]) for e in tilts]
    for why in {w for w, _ in whys}:
        axes = [a for w, a in whys if w == why]
        assert axes in (["alpha"], ["beta"], ["alpha", "beta"]), (why, axes)
    for a, b in calls:
        assert a is None or abs(a) <= profile.limits.alpha_deg
        assert b is None or abs(b) <= 29.7


def test_the_beam_is_open_for_the_exposure_and_the_books_say_so(shared_run, profile) -> None:
    _, result, _, _ = shared_run
    dose = result["dose"]
    each = dose["look_open_s_each"]
    assert len(each) == dose["looks"]
    # The simulator's camera takes the exposure and 0.2 s more; nothing else holds the beam open.
    assert each == pytest.approx([profile.flucam.exposure_s + 0.2] * len(each), abs=1e-6)
    assert dose["looks_open_s"] == pytest.approx(sum(each))
    looks = [e for e in events(result) if e["event"] == "look"]
    assert all(e["camera"] == "flucam" and e["exposure_s"] == profile.flucam.exposure_s for e in looks)
    # No two looks on one spot: the peak is one look's, and the frames'.
    assert dose["peak_e_per_a2"] < 1.5 * max(e["dose_e_per_a2"] for e in looks)


def test_each_look_takes_haadf_out_and_puts_it_back_with_the_beam_closed(shared_run) -> None:
    _, result, _, _ = shared_run
    recorded = events(result)
    haadf = [e["inserted"] for e in recorded if e["event"] == "haadf"]
    assert haadf == [False, True] * result["dose"]["looks"]


def test_the_map_it_ends_with_is_kept_and_a_second_run_starts_from_it(shared_run, profile) -> None:
    sim, _, _, paths = shared_run
    assert paths.tilt_map.exists()
    for axis, by in (("alpha", -2.0), ("beta", 1.0)):  # someone tilted it away by hand
        sim.d.tilt_deg[axis] += by
        sim.d.true_tilt_deg[axis] += by
    sim.d.focus_z_um += -(sim.d.stage_um["x"] - sim.scenario.beta_axis_x_um) * float(np.tan(np.radians(1.0)))
    again = drive("tilt", sim, profile, paths)
    assert again["status"] == "done", again["reason"]
    assert again["map"]["from"].startswith("stored")
    assert again["dose"]["looks"] <= 4


def test_a_lamella_near_betas_axis_needs_no_long_z_scan(profile, paths) -> None:
    """A lamella at x 38 um moves 0.4 um where a fixed 5 um/deg says -10.5, and would cost each scan 11 frames."""
    sim = _sim()
    sim.d.stage_um["x"] = 38.0
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "done", result["reason"]
    assert all(len(scan["frames"]) <= 7 for scan in result["z_scans"]), result["z_scans"]


def test_a_zone_past_what_the_column_reads_is_refused_and_nothing_goes_past_it(profile, paths) -> None:
    sim = _sim(start_tilt_deg=(7.0, -24.0), zone_tilt_deg=(10.0, -33.0))
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "failed"
    assert "past the bound" in result["reason"]
    assert abs(sim.d.tilt_deg["beta"]) <= 29.7
    assert sim.d.blanked and sim.d.haadf_in


def test_a_zone_inside_alpha_s_rating_is_reached(profile, paths) -> None:
    """The old +-15 deg bound refused this."""
    sim = _sim(start_tilt_deg=(27.0, 0.0), zone_tilt_deg=(33.0, -3.0))
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "done", result["reason"]
    assert abs(sim.d.tilt_deg["alpha"] - 33.0) < 1.0


def test_alpha_stops_at_its_rating_although_the_column_reads_80(profile, paths) -> None:
    """The holder's rating is enforced although the simulator's column reads +-80.1."""
    sim = _sim(start_tilt_deg=(30.0, 0.0), zone_tilt_deg=(38.0, -3.0))
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "failed" and "past the bound" in result["reason"]
    assert abs(sim.d.tilt_deg["alpha"]) <= 35.0
    assert sim.d.blanked and sim.d.haadf_in


def test_the_bound_is_what_the_column_reads(profile, paths) -> None:
    sim = _sim()  # the zone at alpha 6.9, beta -6.4
    sim.overrides["tilt_limits_deg"] = {"alpha": (-80.1, 80.1), "beta": (-5.0, 5.0)}
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "failed" and "past the bound" in result["reason"]
    assert abs(sim.d.tilt_deg["beta"]) <= 5.0


def test_a_stop_during_a_look_ends_blanked_with_haadf_back_in(profile, paths) -> None:
    sim = _sim()
    n = {"looks": 0}

    def second_look(s: SimColumn) -> None:
        n["looks"] += 1
        if n["looks"] == 2:
            paths.stop_file.parent.mkdir(parents=True, exist_ok=True)
            paths.stop_file.write_text("stop", encoding="utf-8")
            assert not s.d.haadf_in  # out for the look

    sim.on_look = second_look
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "stopped"
    assert sim.d.blanked and sim.d.haadf_in
    assert result["left"]["blanked"] is True and result["left"]["haadf_inserted"] is True
    assert result["dose"]["looks"] == 2
    assert result["tilt_moves"] == sim.d.tilts  # nothing after the stop
    assert "cannot stop" in result["left"]["note"]


def test_a_stop_ends_it_and_a_requested_stop_blanks_mid_exposure(profile, paths) -> None:
    stop = StopSignal()
    sim = _sim()
    seen = {}

    def press(s: SimColumn) -> None:
        stop.request("Ctrl-C")
        for _ in range(200):
            if s.d.blanked:
                break
            import time

            time.sleep(0.01)
        seen["blanked_during"] = s.d.blanked

    sim.on_look = press
    result = drive("tilt", sim, profile, paths, stop=stop)
    assert result["status"] == "stopped"
    assert seen["blanked_during"] is True
    assert sim.d.haadf_in and sim.d.tilts == 0


def test_a_haadf_that_does_not_come_back_ends_the_run(profile, paths) -> None:
    sim = _sim()
    sim.haadf_stuck_out = True
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "failed"
    assert "HAADF" in result["reason"] and "THE HAADF DETECTOR MAY BE OUT" in result["reason"]
    assert result["dose"]["looks"] == 1 and sim.d.tilts == 0 and sim.d.scans == 1  # the reference frame only
    assert sim.d.blanked
    assert result["left"]["haadf_inserted"] is False


def test_a_haadf_that_will_not_say_is_refused_before_any_dose(profile, paths) -> None:
    sim = _sim()
    sim.haadf_reads_none = True
    with pytest.raises(Refused, match="HAADF"):
        drive("tilt", sim, profile, paths)
    assert sim.open_seconds() == 0.0


def test_the_screen_out_is_refused_before_any_dose(profile, paths) -> None:
    sim = _sim()
    sim.screen_out = True
    with pytest.raises(Refused, match="screen"):
        drive("tilt", sim, profile, paths)
    assert sim.d.flucam_looks == 0


def test_a_first_step_that_misses_measures_the_map_afresh(profile, paths) -> None:
    """Beta turns the pole the other way from the profile's map: the first step lands far from its prediction, the
    map is measured by a test tilt of each axis, and the run goes on from there."""
    sim = _sim(pole_px_per_deg=((16.0, -40.0), (40.0, 18.0)))
    result = drive("tilt", sim, profile, paths)
    notes = [e["text"] for e in events(result) if e["event"] == "note"]
    assert any("measured afresh" in n for n in notes)
    assert [e["label"] for e in result["path"] if e["label"].startswith("tilt_test")] == [
        "tilt_test_alpha", "tilt_test_beta",
    ]
    assert result["status"] == "done", result["reason"]
    assert np.hypot(*sim.true_pole_px()) <= 10.0


def test_a_look_with_no_bands_tilts_nothing(profile, paths) -> None:
    """A detector that reads back out while it is in: its read-back cannot catch that, but the look can. It shows the
    disc and the halo only, the reader finds no pole and says why, and nothing is tilted."""
    sim = _sim()
    said = {"out": False}

    def retract() -> None:
        said["out"] = True
        sim._advance(1.0)

    def insert() -> None:
        said["out"] = False
        sim._advance(1.0)

    sim.retract_haadf, sim.insert_haadf = retract, insert  # type: ignore[method-assign]
    sim.haadf_inserted = lambda: not said["out"]  # type: ignore[method-assign]
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "failed"
    assert "no pole" in result["reason"] and "HAADF" in result["reason"]
    assert sim.d.tilts == 0 and sim.d.blanked and sim.d.haadf_in


def test_a_beta_step_finds_the_height_again(shared_run) -> None:
    _, result, _, _ = shared_run
    scans = result["z_scans"]
    assert scans
    for scan in scans:
        assert len(scan["frames"]) >= 5
        assert abs(scan["moved_um"] - scan["predicted_um"]) < 3.0
        assert scan["peak_over_least"] >= 1.25


def test_z_goes_where_the_height_is(profile, paths) -> None:
    """7.4 deg of beta to the zone is 37 um of height at 5 um/deg, and Z follows it."""
    sim = _sim(start_tilt_deg=(-2.0, 1.0))
    z0 = sim.d.stage_um["z"]
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "done", result["reason"]
    assert abs(sim.d.stage_um["z"] - z0) > 30.0
    assert sim.d.blanked and sim.d.haadf_in


def test_only_the_stage_travel_stops_the_height(profile, paths) -> None:
    sim = _sim(start_tilt_deg=(-2.0, 1.0))
    z0 = sim.d.stage_um["z"]
    sim.overrides["stage_limits_um"] = {"x": (-1000.0, 1000.0), "y": (-1000.0, 1000.0), "z": (z0 - 20.0, z0 + 20.0)}
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "refused" and "past its travel" in result["reason"]
    assert abs(sim.d.stage_um["z"] - z0) <= 20.0
    assert sim.d.blanked and sim.d.haadf_in
