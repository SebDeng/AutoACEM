"""What an independent review found could go wrong on a column, each one held to account here."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from probetune.backends.column import ManualColumn
from probetune.cli import main
from probetune.driver import StopSignal
from probetune.engine import TuneConfig
from probetune.errors import Refused
from probetune.profile import Profile
from probetune.record import RunModel, read_events
from probetune.session import Paths, open_sim, rebase, run_tune, undo


def _wire_tap(backends, on_call) -> None:
    """Call ``on_call(method, params)`` before each call reaches the gateway."""
    real = backends.corrector._transport

    def tapped(method: str, params: Any, timeout_s: float) -> Any:
        replaced = on_call(method, params)
        if replaced is not None:
            return replaced
        return real(method, params, timeout_s)

    backends.corrector._transport = tapped


def _tune(backends, profile, paths, cfg=None, **kw):
    kw.setdefault("gui_idle", True)
    return run_tune(backends, profile, paths, cfg or TuneConfig.quick(), **kw)


# -- a stop reaches the wire ----------------------------------------------------------


def test_a_stop_during_a_writes_status_read_sends_nothing(sim, profile, paths) -> None:
    stop = StopSignal()
    sent: list[str] = []
    seen = {"writing": False}

    def tap(method: str, params: Any) -> None:
        if method == "correctAberration":
            sent.append(params["name"])
            seen["writing"] = True
        elif method == "getInfo" and seen["writing"]:
            stop.request()  # the moment between the driver's check and the write itself

    _wire_tap(sim, tap)
    result = _tune(sim, profile, paths, stop=stop)
    assert result["status"] == "stopped"
    assert len(sent) == 1
    assert len(sim.corrector.ledger.entries()) == 1  # and the refused one was not booked


def test_a_site_stop_file_in_the_policy_shuts_the_wire(profile, tmp_path: Path, capsys) -> None:
    flag = tmp_path / "STOP"
    flag.write_text("stop", encoding="utf-8")
    state = tmp_path / "state"
    policy = tmp_path / "policy.toml"
    policy.write_text(f"[policy]\nstop_file = {json.dumps(str(flag))}\n", encoding="utf-8")
    code = main(
        ["tune", "--backend", "sim", "--fresh", "--gui-idle", "--state-dir", str(state), "--policy",
         str(policy)]
    )
    assert code == 2
    assert "stop file" in capsys.readouterr().err
    assert not (state / "sim" / "ledger.jsonl").exists()
    assert main(["undo", "--backend", "sim", "--gui-idle", "--state-dir", str(state), "--policy",
                 str(policy)]) == 2


def test_a_stop_file_stays_seen_once_seen(tmp_path: Path) -> None:
    flag = tmp_path / "STOP"
    signal = StopSignal(flag)
    assert signal.engaged() is None
    flag.write_text("stop", encoding="utf-8")
    assert signal.engaged()
    flag.unlink()
    assert signal.engaged(), "a reading taken under a stop must not count because it was cleared"


def test_a_stop_ends_an_undo_of_everything_between_writes(sim, profile, paths) -> None:
    _tune(sim, profile, paths)
    before = len(sim.corrector.ledger.entries())
    assert before > 3
    stop = StopSignal()
    count = {"n": 0}

    def tap(method: str, params: Any) -> None:
        if method == "correctAberration":
            count["n"] += 1
            if count["n"] == 2:
                stop.request()

    _wire_tap(sim, tap)
    done = undo(sim, paths, every=True, gui_idle=True, stop=stop)
    assert len(done) == 2
    assert len(sim.corrector.ledger.entries()) == before + 2


# -- what a reply must carry ----------------------------------------------------------


def test_a_reply_that_lacks_a_term_is_not_a_clean_reading(sim, profile, paths) -> None:
    real = sim.corrector._transport

    def thin(method: str, params: Any, timeout_s: float) -> Any:
        reply = real(method, params, timeout_s)
        if method == "acquireTableau":
            keep = ("C1", "A1", "WD", "FWHM")
            return {"aberrations": {k: reply["aberrations"][k] for k in keep}}
        return reply

    sim.corrector._transport = thin
    result = _tune(sim, profile, paths)
    assert result["status"] == "failed"
    assert "has no A2, B2" in result["reason"]
    assert result["writes"] == 0


@pytest.mark.parametrize("cfg", [TuneConfig.quick(goal_pm=1e6), TuneConfig.full(goal_pm=1e6)])
@pytest.mark.parametrize(
    "fill", [None, [math.nan, math.nan], [None, None]], ids=["left out", "nan", "null"]
)
def test_a_standard_without_the_fourth_orders_ends_the_tune(sim, profile, paths, cfg, fill) -> None:
    """Whatever the goal: without D4 and B4 the D50 would read them as zero, and look like one
    reached. Nothing is planned or written from such a reading, and it stays on the record."""
    real = sim.corrector._transport

    def short(method: str, params: Any, timeout_s: float) -> Any:
        reply = real(method, params, timeout_s)
        if method == "acquireTableau" and params["tabType"] == "Standard":
            for term in ("D4", "B4"):
                reply["aberrations"][term] = fill
                if fill is None:
                    del reply["aberrations"][term]
        return reply

    sim.corrector._transport = short
    result = _tune(sim, profile, paths, replace(cfg, exposure_s=0.5))
    assert result["status"] == "failed"
    assert "the Standard reply has no D4, B4" in result["reason"]
    assert "policy.tableau_params" in result["reason"]
    assert "goal" not in result["reason"] and "checks" not in result
    assert result["standard"] == 1 and result["writes"] == 0
    assert sim.corrector.ledger.entries() == [] and sim.column.blanked
    events = [e["event"] for e in read_events(result["record"])]
    assert "measure" in events and "plan" not in events and events[-1] == "end"


def test_a_local_policy_can_ask_the_gateway_for_more(profile, tmp_path: Path) -> None:
    """A site's own tableau parameters reach every Standard of a tune, and its record."""
    local = tmp_path / "local.toml"
    local.write_text('[policy.tableau_params.Standard]\nexample = "value"\n', encoding="utf-8")
    site = Profile.load("acem_spectra_ultra_300kv", policy=local, response="2026-11-03")
    paths = Paths.under(tmp_path / "state")
    backends = open_sim(site, paths, seed=7, exposure_s=0.5, fresh=True)
    backends.set_exposure = lambda seconds: None
    result = _tune(backends, site, paths)
    assert result["status"] == "done", result["reason"]
    asked = [c["params"] for c in backends.corrector.calls if c["method"] == "acquireTableau"]
    standard = [p for p in asked if p["tabType"] == "Standard"]
    fast = [p for p in asked if p["tabType"] == "Fast"]
    assert standard and all(p == {"example": "value", "tabType": "Standard", "angle": 40.0}
                            for p in standard)
    assert fast and all("example" not in p for p in fast)
    start = read_events(result["record"])[0]
    assert start["profile"]["policy"]["tableau_params"] == {"Standard": {"example": "value"}}


def test_an_invalid_reading_stays_on_the_record(sim, profile, paths) -> None:
    sim.corrector.gateway.scenario = replace(sim.corrector.gateway.scenario, probe_px=46.0)
    result = _tune(sim, profile, paths)
    assert result["status"] == "failed"
    measured = [e for e in read_events(result["record"]) if e["event"] == "measure"]
    assert len(measured) == 1
    assert measured[0]["raw"]["aberrations"]["FWHM"][0] == pytest.approx(46.0)
    assert measured[0]["dose_e_per_a2"] > 0
    assert result["dose_e_per_a2"] > 0  # the beam was open, whatever it read


def test_a_tableau_that_fails_is_on_the_record(sim, profile, paths) -> None:
    real = sim.corrector._transport

    def broken(method: str, params: Any, timeout_s: float) -> Any:
        if method == "acquireTableau":
            raise TimeoutError("no reply in 300 s")
        return real(method, params, timeout_s)

    sim.corrector._transport = broken
    result = _tune(sim, profile, paths)
    assert result["status"] == "failed" and "TimeoutError" in result["reason"]
    measured = [e for e in read_events(result["record"]) if e["event"] == "measure"]
    assert "TimeoutError" in measured[0]["failed"]
    assert sim.column.blanked


# -- refused before any dose ----------------------------------------------------------


def test_a_missing_cap_is_refused_before_any_dose(profile, paths) -> None:
    policy = replace(profile.policy, max_step_m={"C1": 60e-9})
    capless = replace(profile, policy=policy)
    backends = open_sim(capless, paths, seed=7, exposure_s=0.5, fresh=True)
    backends.set_exposure = lambda seconds: None
    with pytest.raises(Refused, match="no cap for A2"):
        _tune(backends, capless, paths)
    assert backends.column.unblanks == 0 and backends.corrector.ledger.entries() == []


def test_not_stem_is_refused_before_the_beam_opens(sim, profile, paths) -> None:
    sim.corrector.gateway.mode = "TEM"
    with pytest.raises(Refused, match="STEM only"):
        _tune(sim, profile, paths)
    assert sim.column.unblanks == 0


def test_a_gateway_that_does_not_answer_is_refused_before_the_beam_opens(sim, profile, paths) -> None:
    def gone(method: str, params: Any, timeout_s: float) -> Any:
        raise ConnectionRefusedError("nobody home")

    sim.corrector._transport = gone
    with pytest.raises(Refused, match="does not answer"):
        _tune(sim, profile, paths)
    assert sim.column.unblanks == 0


def test_no_connection_to_the_microscope_needs_the_operators_word(sim, profile, paths) -> None:
    gateway_column = sim.column
    sim.column = ManualColumn()
    with pytest.raises(Refused, match="--by-hand"):
        _tune(sim, profile, paths)
    gateway_column.blanked = False  # the operator holds the beam open
    result = _tune(sim, profile, paths, by_hand=True)
    assert result["status"] == "done", result["reason"]


# -- the record of what went out ------------------------------------------------------


def test_a_write_stopped_between_its_pieces_says_what_went_out(sim, profile, paths) -> None:
    stop = StopSignal()
    count = {"n": 0}

    def tap(method: str, params: Any) -> None:
        if method == "correctAberration":
            count["n"] += 1
            if count["n"] == 1:
                stop.request()

    _wire_tap(sim, tap)
    result = _tune(sim, profile, paths, stop=stop)  # WD goes in 2 pieces from a reload
    assert result["status"] == "stopped" and count["n"] == 1
    model = RunModel.from_file(result["record"])
    wd = model.rounds[0].writes[0]
    assert wd.term == "WD" and wd.pieces == 2
    assert wd.status == "partial" and len(wd.ledger) == 1
    assert model.writes_sent() == 1 == result["writes"]
    assert all(w.status == "unsent" for w in model.rounds[0].writes[1:])


def test_a_stop_while_asking_leaves_nothing_pending(sim, profile, paths) -> None:
    stop = StopSignal()

    def approve(write) -> bool:
        stop.request()
        return False

    result = _tune(sim, profile, paths, writes="confirm", approve=approve, stop=stop)
    assert result["status"] == "stopped"
    model = RunModel.from_file(result["record"])
    assert model.pending() is None
    assert {w.status for w in model.rounds[0].writes} == {"unsent"}


def test_a_sink_that_fails_ends_the_run_and_the_beam_still_blanks(sim, profile, paths) -> None:
    def full_disk(event: dict) -> None:
        if event["event"] == "round":
            raise OSError(28, "no space left on device")

    result = _tune(sim, profile, paths, sinks=[full_disk])
    assert result["status"] == "failed"
    assert "record could not be written" in result["reason"]
    assert result["writes"] == 0 and sim.column.blanked


def test_an_undo_says_why_too(sim, profile, paths) -> None:
    _tune(sim, profile, paths)
    (entry,) = undo(sim, paths, gui_idle=True, started_by="agent")
    assert entry["why"] == "undo" and entry["started_by"] == "agent"
    assert entry["undo_of"] is not None


# -- the simulator is never the column ------------------------------------------------


def test_a_command_must_name_its_backend(tmp_path: Path, capsys) -> None:
    for command in (["tune", "--gui-idle"], ["rebase", "why"], ["undo"], ["ledger"], ["status"]):
        with pytest.raises(SystemExit) as caught:
            main([*command, "--state-dir", str(tmp_path)])
        assert caught.value.code == 2
        assert "--backend" in capsys.readouterr().err


def test_the_simulator_refuses_an_address(tmp_path: Path, capsys) -> None:
    code = main(
        ["tune", "--backend", "sim", "--host", "10.0.0.1", "--gui-idle", "--state-dir", str(tmp_path)]
    )
    assert code == 2
    assert "touches no column" in capsys.readouterr().err


def test_a_result_says_where_it_ran(tmp_path: Path, capsys) -> None:
    assert main(["tune", "--backend", "sim", "--fresh", "--gui-idle", "--json", "--state-dir",
                 str(tmp_path), "--seed", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "simulator"


def test_a_ledger_belongs_to_the_corrector_not_the_profile(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    one, two = Paths.default_ceos("10.0.0.1", 7072), Paths.default_ceos("10.0.0.1", 7072)
    assert one.ledger == two.ledger and one.lock == two.lock
    assert Paths.default_ceos("10.0.0.2", 7072).ledger != one.ledger
    assert Paths.default_sim().ledger != one.ledger


def test_a_rebase_of_the_simulator_leaves_the_columns_ledger_alone(profile, tmp_path: Path) -> None:
    column = Paths.under(tmp_path)
    column.root.mkdir(parents=True, exist_ok=True)
    column.ledger.write_text('{"seq": 1, "name": "A1", "value_m": [1e-9, 0.0], "undo_of": null}\n',
                             encoding="utf-8")
    simulated = column.for_sim()
    backends = open_sim(profile, simulated, seed=1)
    rebase(backends, simulated, "simulated")
    assert len(column.ledger.read_text(encoding="utf-8").splitlines()) == 1
