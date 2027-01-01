"""Whole runs on the simulator: the path, the beam, the stop, the confirmations, the record."""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
import pytest

from probetune.backends.sim import SimColumn, random_injection
from probetune.driver import StopSignal, dose_of
from probetune.engine import TuneConfig
from probetune.errors import Refused
from probetune.offsets import OffsetBook
from probetune.profile import Profile
from probetune.record import RunModel, read_events
from probetune.session import Paths, WriterBusy, WriterLock, open_sim, run_checks, run_tune


def _tune(sim, profile, paths, cfg=None, **kw):
    kw.setdefault("gui_idle", True)
    return run_tune(sim, profile, paths, cfg or TuneConfig.quick(), **kw)


# -- the path -------------------------------------------------------------------------


def test_a_quick_tune_follows_the_columns_path(sim, profile, paths) -> None:
    result = _tune(sim, profile, paths)
    assert result["status"] == "done", result["reason"]
    d = [r["d50_pm"] for r in result["rounds"]]
    # A column after a reload reads 580 to 870 pm first, about 290 second, and ends by 65.
    assert 500 < d[0] < 1100
    assert 150 < d[1] < 450
    assert d[-1] < 70
    assert result["checks"]["mean_d50_pm"] < 70
    assert result["standard"] == 1 and 2 <= result["fast"] <= 4
    assert result["minutes"] < 9
    # Run 7 cycle 3: 3.9 min, 2 695 e/A^2. The tune's own dose, before its checks.
    assert 2000 < result["dose_e_per_a2"] < 4500


def test_a_full_tune_ends_on_a_standard(sim, profile, paths) -> None:
    cfg = TuneConfig.full(exposure_s=0.5)
    result = _tune(sim, profile, paths, cfg)
    assert result["status"] == "done", result["reason"]
    assert result["fast"] == 0
    assert result["rounds"][-1]["kind"] == "Standard"
    assert result["checks"]["mean_d50_pm"] < 70


def test_a_c1a1_after_a_standards_writes_touches_only_a1_and_c1(sim, profile, paths) -> None:
    cfg = TuneConfig.full(exposure_s=0.5, c1a1_follow=1)
    result = _tune(sim, profile, paths, cfg)
    assert result["status"] == "done", result["reason"]
    rounds = result["rounds"]
    assert rounds[0]["kind"] == "Standard" and rounds[-1]["kind"] == "Standard"
    follow = [r for r in rounds if r["kind"] == "C1A1"]
    assert [r["round"] for r in follow] == ["R1.C1"]  # after the first Standard only
    for r in follow:
        assert "WD" not in r["state"]  # no reading of it, and the plan's model does not carry its write
        assert all(why.startswith(("A1 ", "C1 ")) for why in r["decisions"]), r["decisions"]
    assert result["checks"]["mean_d50_pm"] < 70


def test_a_full_tune_takes_no_c1a1_unless_asked(sim, profile, paths) -> None:
    result = _tune(sim, profile, paths, TuneConfig.full(exposure_s=0.5))
    assert not [r for r in result["rounds"] if r["kind"] == "C1A1"]


def test_the_record_holds_the_rules_it_ran_under(sim, profile, paths) -> None:
    result = _tune(sim, profile, paths)
    events = read_events(result["record"])
    start = events[0]
    assert start["event"] == "start" and start["schema"] == 1
    assert start["profile"]["gain"]["A1"] == 1.30
    assert start["config"]["goal_pm"] == 54.9
    assert events[-1]["event"] == "end" and events[-1]["status"] == "done"
    model = RunModel.from_file(result["record"])
    assert model.status == "done"
    assert model.writes_sent() == result["writes"] > 0
    assert model.checks["n"] == 3
    assert model.rounds[0].writes and model.rounds[0].writes[0].status == "sent"
    assert model.rounds[0].planned_d50_pm is not None


def test_every_ledger_entry_says_why_and_which_run(sim, profile, paths) -> None:
    result = _tune(sim, profile, paths)
    entries = sim.corrector.ledger.entries()
    assert len(entries) == result["writes"]
    for entry in entries:
        assert entry["run"] == result["run"]
        assert entry["why"] and entry["started_by"] == "operator"
        assert entry["result"] == {"applied": entry["name"]}


def test_dose_is_the_baselines(profile) -> None:
    assert dose_of(profile, "Standard", 0.7) == pytest.approx(1961, abs=3)
    assert dose_of(profile, "Standard", 0.5) == pytest.approx(1400, abs=3)
    assert dose_of(profile, "Fast", 0.5) == pytest.approx(568, abs=2)
    assert dose_of(profile, "C1A1", 0.5) == pytest.approx(159, abs=1)


# -- the beam -------------------------------------------------------------------------


def test_the_beam_opens_only_for_tableaux_and_ends_blanked(sim, profile, paths) -> None:
    result = _tune(sim, profile, paths)
    column = sim.column
    assert column.blanked
    assert column.unblanks == result["standard"] + result["fast"] + 3  # the three checks


def test_a_blanker_that_does_not_close_ends_the_run_and_says_so(sim, profile, paths) -> None:
    sim.column.fail_to_blank = True
    result = _tune(sim, profile, paths)
    assert result["status"] == "failed"
    assert "the beam may be open" in result["reason"].lower()
    assert result["writes"] == 0


def test_a_wrong_field_is_refused_before_the_beam_opens(sim, profile, paths) -> None:
    sim.column.field_m = 5.56e-6
    result = _tune(sim, profile, paths)
    assert result["status"] == "failed"
    assert "the field is" in result["reason"]
    assert sim.column.unblanks == 0


def test_an_invalid_probe_ends_the_run_before_any_write(sim, profile, paths) -> None:
    sim.corrector.gateway.scenario = replace(sim.corrector.gateway.scenario, probe_px=46.0)
    result = _tune(sim, profile, paths)
    assert result["status"] == "failed"
    assert "get near focus first" in result["reason"]
    assert result["writes"] == 0


# -- the stop -------------------------------------------------------------------------


def test_a_stop_blanks_at_once_and_writes_no_more(profile, paths) -> None:
    backends = open_sim(profile, paths, seed=7, exposure_s=0.5, speed=400.0, fresh=True)
    backends.set_exposure = lambda seconds: None
    stop = StopSignal()
    seen: list[dict] = []
    blanked_at_stop: list[bool] = []

    def sink(event: dict) -> None:
        seen.append(event)
        if event["event"] == "write" and event["sent"]:
            stop.request()
        if event["event"] == "stop":
            blanked_at_stop.append(backends.column.blanked)

    result = _tune(backends, profile, paths, sinks=[sink], stop=stop)
    assert result["status"] == "stopped"
    assert backends.column.blanked
    writes = [e for e in seen if e["event"] == "write"]
    assert len(writes) == 1
    assert seen[-1]["event"] == "end"


def test_a_stop_in_the_middle_of_a_tableau_blanks_while_it_runs(profile, paths) -> None:
    backends = open_sim(profile, paths, seed=7, exposure_s=0.5, speed=100.0, fresh=True)
    backends.set_exposure = lambda seconds: None
    stop = StopSignal()
    timer = threading.Timer(0.3, stop.request)  # the tableau takes 1 s at this speed
    timer.start()
    result = _tune(backends, profile, paths, stop=stop)
    timer.join()
    assert result["status"] == "stopped"
    assert backends.column.blanked and result["writes"] == 0
    assert result["measurements"] == 0  # a tableau the stop cut short is not a measurement


def test_a_stop_file_stops_a_run_from_another_process(sim, profile, paths, tmp_path) -> None:
    flag = tmp_path / "STOP"
    flag.write_text("stop")
    result = _tune(sim, profile, paths, stop=StopSignal(flag))
    assert result["status"] == "stopped"
    assert "stop file" in result["reason"]
    assert sim.column.unblanks == 0


# -- the operator's choice ------------------------------------------------------------


def test_a_dry_run_measures_and_writes_nothing(sim, profile, paths) -> None:
    before = dict(sim.corrector.gateway.state)
    result = _tune(sim, profile, paths, writes="dry", gui_idle=False)
    assert result["status"] == "done", result["reason"]
    assert result["writes"] == 0 and sim.corrector.ledger.entries() == []
    assert sim.corrector.gateway.state == before
    model = RunModel.from_file(result["record"])
    assert {w.status for w in model.rounds[0].writes} == {"dry"}


def test_a_dry_run_keeps_no_offset(profile, paths) -> None:
    backends = open_sim(profile, paths, seed=7, exposure_s=0.5, fresh=True)
    backends.set_exposure = lambda seconds: None
    result = _tune(backends, profile, paths, writes="dry", gui_idle=False)
    assert result["offset_measured"]
    assert OffsetBook(paths.offsets).stored(0.5) is None


def test_confirm_each_sends_what_is_approved_and_skips_the_rest(sim, profile, paths) -> None:
    asked: list[str] = []

    def approve(write) -> bool:
        asked.append(write.term)
        return write.term != "A1"

    result = _tune(sim, profile, paths, writes="confirm", approve=approve)
    assert result["status"] == "done", result["reason"]
    assert asked and "A1" in asked
    names = {e["name"] for e in sim.corrector.ledger.entries()}
    assert "A1" not in names and "A2" in names
    model = RunModel.from_file(result["record"])
    assert any(w.status == "skipped" for w in model.rounds[0].writes)


def test_a_skipped_write_is_not_assumed_to_have_landed(sim, profile, paths) -> None:
    result = _tune(sim, profile, paths, writes="confirm", approve=lambda w: w.term != "C3")
    first = result["rounds"][0]
    second = result["rounds"][1]
    assert any("C3" in line for line in first["skipped"])
    assert second["state"]["C3"][0] == pytest.approx(first["state"]["C3"][0])


# -- refusals before any dose ---------------------------------------------------------


def _off(profile: Profile, **changes) -> Profile:
    return replace(profile, policy=replace(profile.policy, **changes))


def test_the_shipped_profile_cannot_drive_a_column(profile) -> None:
    assert profile.policy.measure == "off" and profile.policy.writes == "off"
    assert profile.policy.semantics == "unknown"


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"gui_idle": False}, "S-CORR GUI"),
    ],
)
def test_a_tune_that_could_not_write_is_refused_first(sim, profile, paths, kw, match) -> None:
    with pytest.raises(Refused, match=match):
        run_tune(sim, profile, paths, TuneConfig.quick(), **kw)
    assert sim.column.unblanks == 0


def test_a_tune_under_a_policy_that_cannot_write_is_refused_first(profile, paths) -> None:
    backends = open_sim(profile, paths, seed=7, exposure_s=0.5, fresh=True)
    backends.set_exposure = lambda seconds: None
    backends.corrector.policy = replace(backends.corrector.policy, writes="sign_test")
    with pytest.raises(Refused, match="policy.writes"):
        _tune(backends, profile, paths)
    assert backends.column.unblanks == 0


def test_an_exposure_nobody_set_is_refused_first(profile, paths) -> None:
    backends = open_sim(profile, paths, seed=7, exposure_s=0.5, fresh=True)
    assert backends.set_exposure is None
    with pytest.raises(Refused, match="tableau exposure of 0.5 s"):
        _tune(backends, profile, paths)
    result = _tune(backends, profile, paths, exposure_confirmed=True)
    assert result["status"] == "done", result["reason"]


def test_one_writer_at_a_time(sim, profile, paths) -> None:
    with WriterLock(paths.lock), pytest.raises(WriterBusy):
        _tune(sim, profile, paths)
    result = _tune(sim, profile, paths)
    assert result["status"] == "done", result["reason"]


# -- checks ---------------------------------------------------------------------------


def test_checks_only_write_nothing(sim, profile, paths) -> None:
    result = run_checks(sim, profile, paths, 3, exposure_s=0.5)
    assert result["status"] == "done", result["reason"]
    assert result["writes"] == 0 and sim.corrector.ledger.entries() == []
    assert result["checks"]["n"] == 3 and len(result["checks"]["d50s_pm"]) == 3


# -- the blind injection --------------------------------------------------------------


_SIZES = {"C3": 3e-6, "S3": 1e-6, "A3": 1.5e-6, "D4": 6e-6, "B4": 15e-6, "A4": 15e-6}


def _injected(profile: Profile, paths: Paths, *, seed: int, sizes: dict | None = None):
    backends = open_sim(profile, paths, seed=seed, exposure_s=0.5, fresh=True)
    gateway = backends.corrector.gateway
    gateway.seed_offsets(OffsetBook(paths.offsets), 0.5)
    backends.set_exposure = lambda seconds: None
    # A tuned column, then the unknown state on top of it.
    _tune(backends, profile, paths, TuneConfig.quick(verify_n=0))
    backends.corrector.ledger.rebase("the test's start")
    rng = __import__("random").Random(seed)
    gateway.inject(random_injection(_SIZES if sizes is None else sizes, rng=rng))
    return backends


def test_a_stored_offset_is_fooled_by_an_unknown_high_order_state(profile, tmp_path) -> None:
    """It reports convergence on a false reading.

    With 0.3 um of S3, so that the terms the tune never writes stay under the goal and the tune runs
    its Fast rounds (with 1 um it now stops for a person first: the next test). Seeds 1 and 2 report
    convergence near 62 pm on a probe of about 132 pm.
    """
    checks, believed = [], []
    for seed in range(3):
        paths = Paths.under(tmp_path / f"s{seed}")
        backends = _injected(profile, paths, seed=seed, sizes={**_SIZES, "S3": 0.3e-6})
        result = _tune(backends, profile, paths)
        assert result["status"] == "done", result["reason"]
        checks.append(result["checks"]["mean_d50_pm"])
        believed.append(result["rounds"][-1]["d50_pm"])
    assert np.median(checks) > 110
    assert np.median(believed) < 100
    assert np.median(checks) - np.median(believed) > 40


def test_an_unwritable_high_order_state_stops_the_tune_for_a_person(profile, tmp_path) -> None:
    """With 1 um of S3 injected (never written), S3 and B4 alone hold the D50 over the goal: the tune
    stops at its first Standard, before a Fast round can be fooled, and believes about what is true."""
    for seed in range(3):
        paths = Paths.under(tmp_path / f"s{seed}")
        backends = _injected(profile, paths, seed=seed)
        result = _tune(backends, profile, paths)
        assert result["status"] == "done", result["reason"]
        assert "never writes (S3, B4)" in result["reason"] and "a person decides" in result["reason"]
        assert [r["kind"] for r in result["rounds"]] == ["Standard"]
        truth, belief = result["checks"]["mean_d50_pm"], result["rounds"][-1]["d50_pm"]
        assert abs(belief - truth) < 0.2 * truth


def test_a_measured_offset_is_not_fooled_by_it(profile, tmp_path) -> None:
    checks = []
    for seed in range(3):
        paths = Paths.under(tmp_path / f"s{seed}")
        backends = _injected(profile, paths, seed=seed)
        result = _tune(backends, profile, paths, TuneConfig.quick(measure_offset=True))
        assert result["status"] == "done", result["reason"]
        checks.append(result["checks"]["mean_d50_pm"])
    # S3 stays in, unwritten: the prediction was 64-95 pm, against about 280 for the stored offset.
    assert np.median(checks) < 110


def test_the_column_in_the_simulator_is_not_a_real_one() -> None:
    assert SimColumn(None).label == "simulator"
