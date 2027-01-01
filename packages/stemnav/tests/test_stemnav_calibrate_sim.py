"""The calibration on the simulator: it measures the true map, keeps it with its conditions, and refuses a weak
one without touching the map in use."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from stemnav.backends.sim import Scenario, SimColumn, scenario_with
from stemnav.driver import StopSignal
from stemnav.errors import Refused
from stemnav.profile import Profile
from stemnav.session import Paths, current_map, run_calibrate, status_report


def _calibrate(sim: SimColumn, profile: Profile, paths: Paths, **kwargs) -> dict:
    kwargs.setdefault("field_nm", 5560.0)
    kwargs.setdefault("step_um", None)
    return run_calibrate(sim, profile, paths, on_column=False, stop=StopSignal([paths.stop_file]), **kwargs)


@pytest.mark.parametrize("rotation_deg", [0.0, 30.0, -20.0])
def test_it_measures_the_true_map_at_the_scan_rotation_it_runs_at(
    profile: Profile, paths: Paths, rotation_deg: float
) -> None:
    sim = SimColumn(scenario_with(Scenario(), {"scan_rotation_deg": rotation_deg}), seed=2)
    result = _calibrate(sim, profile, paths)
    assert result["status"] == "done", result["reason"]
    assert np.array(result["matrix"]) == pytest.approx(sim.matrix(), abs=0.01)
    stored = current_map(paths, profile)
    assert stored.scan_rotation_rad == pytest.approx(math.radians(rotation_deg))
    assert stored.field_nm == 5560.0 and stored.convention == "autoacem"
    assert stored.tilt_deg == pytest.approx((1.0, 0.0))
    assert stored.source.startswith("calibrate")
    assert all(m["disagreement"] < 0.05 for m in result["test_moves"])
    assert sim.d.blanked is True and sim.d.frames_with_beam_left_open == 0
    # The default step: a quarter of the field.
    assert result["test_moves"][0]["step_um"] == pytest.approx(1.39)


def test_a_new_calibration_is_what_status_and_the_next_goto_use(profile: Profile, paths: Paths) -> None:
    sim = SimColumn(seed=1)
    before = status_report(sim, profile, paths, on_column=False)
    assert before["map"]["from"] == "the profile"
    assert _calibrate(sim, profile, paths)["status"] == "done"
    after = status_report(sim, profile, paths, on_column=False)
    assert after["map"]["from"] == "a calibration on this backend"
    assert after["map"]["now"]["rotated_by_deg"] == 0.0
    history = paths.maps_log.read_text(encoding="utf-8").splitlines()
    assert len(history) == 1 and json.loads(history[0])["convention"] == "autoacem"


def test_a_featureless_field_is_refused_and_the_map_in_use_is_kept(profile: Profile, paths: Paths) -> None:
    good = SimColumn(seed=1)
    assert _calibrate(good, profile, paths)["status"] == "done"
    kept = paths.stage_map.read_text(encoding="utf-8")
    flat = SimColumn(scenario_with(Scenario(), {"featureless": True}), seed=1)
    result = _calibrate(flat, profile, paths)
    assert result["status"] == "failed" and "no structure" in result["reason"]
    assert result["map_stored"] is None
    assert paths.stage_map.read_text(encoding="utf-8") == kept
    assert flat.d.legs == [[-1.0, -1.0], [1.0, 1.0]]  # the preload, and no test move


def test_without_the_approach_the_backlash_makes_the_calibration_refuse_itself(
    profile: Profile, paths: Paths
) -> None:
    """The out and back moves disagree by the backlash: what short test moves carry."""
    plain = replace(profile, moves=replace(profile.moves, approach_um=0.0, preload=False))
    sim = SimColumn(seed=1)
    result = _calibrate(sim, plain, paths)
    assert result["status"] == "failed"
    assert "apart" in result["reason"] or "from where it started" in result["reason"]
    assert not paths.stage_map.exists()


def test_a_stage_that_does_not_move_is_caught(profile: Profile, paths: Paths) -> None:
    sim = SimColumn(seed=1)
    real_move = sim.move_stage

    def stuck(dx: float, dy: float) -> None:
        held = list(sim.d.held_um), list(sim.d.drive_um)
        real_move(dx, dy)
        sim.d.held_um, sim.d.drive_um = held  # the read-back moved; the specimen did not

    sim.move_stage = stuck  # type: ignore[method-assign]
    result = _calibrate(sim, profile, paths)
    assert result["status"] == "failed" and "did not move" in result["reason"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"step_um": 0.6}, "at least 1"),
        ({"field_nm": 1390.0}, "calibrate at a larger field"),
        ({"field_nm": 300.0}, "navigates on"),
        ({"field_nm": 5560.0, "step_um": 4.5}, "the longest leg"),
    ],
)
def test_a_calibration_that_cannot_be_strong_is_refused_before_any_move(
    profile: Profile, paths: Paths, kwargs: dict, match: str
) -> None:
    sim = SimColumn(seed=1)
    with pytest.raises(Refused, match=match):
        _calibrate(sim, profile, paths, **kwargs)
    assert sim.d.legs == [] and sim.d.frames == 0
