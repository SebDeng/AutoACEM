"""The corrector over the CEOS gateway: the ladder of writes, the ledger, the CLI (DESIGN §3.31).

Everything runs against ``corrector.fake.FakeGateway``. Nothing here knows how
the real kernel answers: the reply shapes are those open-source clients read, and
which way ``correctAberration`` acts is what the sign test on the column measures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autoacem.cli import main
from autoacem.config import CorrectorPolicyConfig
from autoacem.corrector import Corrector, CorrectorRefused, Ledger, parse_coefficients
from autoacem.corrector.fake import DEFAULT_STATE, FakeGateway
from autoacem.tem.door import EStopEngaged

_SIGN_TEST = CorrectorPolicyConfig(
    measure="on", writes="sign_test", max_step_m={"C1": 50e-9}, max_total_m={"C1": 100e-9}
)
_ON = CorrectorPolicyConfig(
    measure="on",
    writes="on",
    semantics="compensate",
    max_step_m={"C1": 50e-9, "A1": 30e-9},
    max_total_m={"C1": 100e-9, "A1": 30e-9},
)


def _corrector(
    tmp_path: Path, policy: CorrectorPolicyConfig = _SIGN_TEST, **fake: Any
) -> tuple[Corrector, FakeGateway]:
    gateway = FakeGateway(**fake)
    return Corrector(policy, gateway, Ledger(tmp_path / "ledger.jsonl")), gateway


# -- reading a reply ------------------------------------------------------------------


def test_coefficients_are_read_from_the_shapes_a_reply_may_take() -> None:
    nested = {"aberrations": {"C1": 1e-9, "A1": [2e-9, -3e-9], "note": "x", "B2": {"x": 4e-9}}}
    assert parse_coefficients(nested) == {
        "C1": (1e-9,),
        "A1": (2e-9, -3e-9),
        "B2": (4e-9, 0.0),
    }
    assert parse_coefficients({"C1": 5e-9}) == {"C1": (5e-9,)}
    assert parse_coefficients([1, 2]) == {} and parse_coefficients(None) == {}
    assert parse_coefficients({"aberrations": {"flag": True}}) == {}


# -- the ladder -----------------------------------------------------------------------


def test_everything_is_off_until_the_site_sets_it(tmp_path: Path) -> None:
    corrector, gateway = _corrector(tmp_path, CorrectorPolicyConfig())
    assert "FAKE" in corrector.info().summary()  # getInfo reads, and is never gated
    with pytest.raises(CorrectorRefused, match="policy.measure is off"):
        corrector.measure_c1a1()
    with pytest.raises(CorrectorRefused, match="policy.writes is off"):
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    assert gateway.state == DEFAULT_STATE
    assert [c["method"] for c in corrector.calls] == ["getInfo"]


def test_the_sign_test_writes_c1_alone_and_tells_the_semantics(tmp_path: Path) -> None:
    for semantics, direction in (("compensate", -1.0), ("offset", +1.0)):
        corrector, gateway = _corrector(tmp_path / semantics, semantics=semantics)
        before = corrector.measure_c1a1().coefficients["C1"][0]
        entry = corrector.nudge("C1", (20e-9, 0.0), gui_idle=True)
        after = corrector.measure_c1a1().coefficients["C1"][0]
        assert after - before == pytest.approx(direction * 20e-9)
        assert entry["change_m"] is None  # nobody knows the semantics yet
        with pytest.raises(CorrectorRefused, match="allows C1 alone"):
            corrector.nudge("A1", (5e-9, 0.0), gui_idle=True)
        corrector.undo(gui_idle=True)
        assert gateway.state["C1"] == pytest.approx(DEFAULT_STATE["C1"])
        assert corrector.ledger.outstanding() == {}


@pytest.mark.parametrize(
    ("policy", "name", "value", "gui_idle", "match"),
    [
        (_SIGN_TEST, "C1", (10e-9, 0.0), False, "--gui-idle"),
        (_SIGN_TEST, "C1", (60e-9, 0.0), True, "per-call cap"),
        (_SIGN_TEST, "C1", (10e-9, 1e-9), True, "C1 is a scalar"),
        (_SIGN_TEST, "C1", (float("nan"), 0.0), True, "not a finite value"),
        (_SIGN_TEST, "C5", (1e-9, 0.0), True, "writes only"),
        (_SIGN_TEST, "WD", (1e-3, 0.0), True, "allows C1 alone"),
        (_ON, "C3", (1e-6, 0.0), True, "no bound"),
        (_ON, "B2", (10e-9, 0.0), True, "no bound"),
        (_ON.model_copy(update={"semantics": "unknown"}), "A1", (1e-9, 0.0), True, "unknown"),
    ],
)
def test_a_write_outside_the_ladder_is_refused_before_it_is_sent(
    tmp_path: Path,
    policy: CorrectorPolicyConfig,
    name: str,
    value: tuple[float, float],
    gui_idle: bool,
    match: str,
) -> None:
    corrector, gateway = _corrector(tmp_path, policy)
    with pytest.raises(CorrectorRefused, match=match):
        corrector.nudge(name, value, gui_idle=gui_idle)
    assert gateway.state == DEFAULT_STATE and corrector.ledger.entries() == []
    assert "correctAberration" not in [c["method"] for c in corrector.calls]


def test_the_ledger_caps_a_walk_of_small_steps(tmp_path: Path) -> None:
    corrector, _ = _corrector(tmp_path, _ON)
    corrector.nudge("A1", (20e-9, 0.0), gui_idle=True)
    with pytest.raises(CorrectorRefused, match="ledger would stand at 40.00 nm"):
        corrector.nudge("A1", (20e-9, 0.0), gui_idle=True)
    assert corrector.nudge("A1", (-10e-9, 0.0), gui_idle=True)["change_m"] == [10e-9, -0.0]


def test_undo_walks_the_ledger_back_newest_first(tmp_path: Path) -> None:
    corrector, gateway = _corrector(tmp_path, _ON)
    corrector.nudge("C1", (30e-9, 0.0), gui_idle=True)
    corrector.nudge("A1", (0.0, 15e-9), gui_idle=True)
    first = corrector.undo(gui_idle=True)
    assert first is not None and first["name"] == "A1" and first["undo_of"] == 2
    second = corrector.undo(gui_idle=True)
    assert second is not None and second["name"] == "C1" and second["undo_of"] == 1
    assert corrector.undo(gui_idle=True) is None
    assert gateway.state["A1"] == pytest.approx(DEFAULT_STATE["A1"])
    # A new process sees the same ledger.
    assert Ledger(tmp_path / "ledger.jsonl").outstanding() == {}


def test_the_corrector_is_written_and_measured_in_stem_only(tmp_path: Path) -> None:
    corrector, gateway = _corrector(tmp_path, mode="TEM")
    with pytest.raises(CorrectorRefused, match="STEM only"):
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    with pytest.raises(CorrectorRefused, match="STEM only"):
        corrector.measure_c1a1()
    assert gateway.state == DEFAULT_STATE


def test_the_door_refuses_before_anything_is_sent_and_books_nothing(tmp_path: Path) -> None:
    gateway = FakeGateway()
    calls = {"n": 0}

    def door() -> None:
        calls["n"] += 1
        if calls["n"] > 1:  # getInfo passes, then the operator presses STOP
            raise EStopEngaged("E-stop is engaged")

    corrector = Corrector(_SIGN_TEST, gateway, Ledger(tmp_path / "l.jsonl"), before_call=door)
    with pytest.raises(EStopEngaged):
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    assert corrector.ledger.entries() == [] and gateway.state == DEFAULT_STATE


def test_a_write_that_fails_on_the_wire_is_booked_as_sent(tmp_path: Path) -> None:
    gateway = FakeGateway()

    def flaky(method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        if method == "correctAberration":
            raise TimeoutError("no reply in 5 s")
        return gateway(method, params, timeout_s)

    corrector = Corrector(_SIGN_TEST, flaky, Ledger(tmp_path / "l.jsonl"))
    with pytest.raises(TimeoutError):
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    (entry,) = corrector.ledger.entries()
    assert entry["result"] == {"error": "TimeoutError: no reply in 5 s"}
    assert corrector.ledger.outstanding() == {"C1": (10e-9, 0.0)}  # the worse case, for the caps


def test_a_write_is_booked_before_it_goes_out(tmp_path: Path) -> None:
    """The E-stop's watcher kills the process mid-call; the write must already be booked."""
    gateway = FakeGateway()
    ledger = Ledger(tmp_path / "l.jsonl")
    seen: list[Any] = []

    def watching(method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        if method == "correctAberration":
            seen.append(ledger.entries()[-1]["result"])
        return gateway(method, params, timeout_s)

    corrector = Corrector(_SIGN_TEST, watching, ledger)
    entry = corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    assert seen == ["pending"] and entry["result"] == {"applied": "C1"}
    assert ledger.entries()[-1]["result"] == {"applied": "C1"}


def test_c1_goes_on_the_wire_as_the_config_says(tmp_path: Path) -> None:
    for form, wire in (("pair", [10e-9, 0.0]), ("single", [10e-9])):
        policy = _SIGN_TEST.model_copy(update={"c1_value": form})
        corrector, _ = _corrector(tmp_path / form, policy)
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
        sent = [c for c in corrector.calls if c["method"] == "correctAberration"]
        assert sent[0]["params"] == {"name": "C1", "value": wire}


def test_a_tableau_is_held_to_the_known_types_and_angles(tmp_path: Path) -> None:
    corrector, _ = _corrector(tmp_path)
    corrector.tableau("Standard", 18.0)
    sent = [c for c in corrector.calls if c["method"] == "acquireTableau"]
    assert sent[-1]["params"] == {"tabType": "Standard", "angle": 18.0}
    for bad in (("Quick", 9.0), ("Fast", 41.0)):
        with pytest.raises(CorrectorRefused):
            corrector.tableau(*bad)


def test_a_bound_is_a_positive_length_on_a_writable_name() -> None:
    with pytest.raises(ValidationError, match="positive length"):
        CorrectorPolicyConfig(max_step_m={"C1": -1e-9})
    with pytest.raises(ValidationError):
        CorrectorPolicyConfig(max_step_m={"C5": 1e-9})  # type: ignore[dict-item]
    assert CorrectorPolicyConfig(max_step_m={"WD": 3e-3, "D4": 4e-6}).max_step_m["WD"] == 3e-3


#: A tuning policy: automation writes WD too, and steps the high orders toward their targets.
_TUNE = _ON.model_copy(
    update={
        "max_step_m": {"C1": 50e-9, "A1": 30e-9, "WD": 3e-3, "C3": 3e-6, "D4": 6e-6},
        "max_total_m": {"C1": 100e-9, "A1": 30e-9, "WD": 10e-3, "C3": 6e-6, "D4": 12e-6},
    }
)


def test_wd_and_the_high_orders_are_written_within_their_caps(tmp_path: Path) -> None:
    corrector, gateway = _corrector(tmp_path, _TUNE)
    wd = corrector.measure_c1a1().coefficients["WD"]
    corrector.nudge("WD", (0.5 * wd[0], 0.5 * wd[1]), gui_idle=True)  # half the tilt, compensated
    assert gateway.state["WD"] == pytest.approx((0.5 * wd[0], 0.5 * wd[1]))
    corrector.nudge("C3", (-0.5e-6, 0.0), gui_idle=True)
    assert gateway.state["C3"][0] == pytest.approx(DEFAULT_STATE["C3"][0] + 0.5e-6)
    with pytest.raises(CorrectorRefused, match="4.000 mrad exceeds the 3.000 mrad"):
        corrector.nudge("WD", (4e-3, 0.0), gui_idle=True)
    with pytest.raises(CorrectorRefused, match="C3 is a scalar"):
        corrector.nudge("C3", (1e-6, 1e-6), gui_idle=True)
    with pytest.raises(CorrectorRefused, match="no bound"):
        corrector.nudge("A3", (0.5e-6, 0.0), gui_idle=True)  # writable, but no cap is set
    corrector.undo(gui_idle=True)
    corrector.undo(gui_idle=True)
    for name, value in DEFAULT_STATE.items():
        assert gateway.state[name] == pytest.approx(value)
    assert corrector.ledger.outstanding() == {}


def test_the_fake_couples_one_coefficient_into_another_when_told() -> None:
    gateway = FakeGateway(semantics="offset", coupling={("A2", "D4"): 0.5})
    gateway("correctAberration", {"name": "A2", "value": [100e-9, 0.0]}, 5.0)
    d4 = gateway("acquireTableau", {}, 5.0)["aberrations"]["D4"]
    assert d4 == pytest.approx([DEFAULT_STATE["D4"][0] + 50e-9, DEFAULT_STATE["D4"][1]])


# -- the command ----------------------------------------------------------------------


def _config(tmp_path: Path, policy: str) -> Path:
    path = tmp_path / "site.yaml"
    path.write_text(
        "name: corrector-test\n"
        "backend: {kind: twin}\n"
        "corrector:\n"
        "  kind: fake\n"
        "  host: fake\n"
        f"  policy: {policy}\n"
        "tem:\n"
        f"  journal_root: {tmp_path}\n"
        f"  stop_flag: {tmp_path / 'STOP'}\n",
        encoding="utf-8",
    )
    return path


def test_the_command_logs_every_call_and_keeps_every_reply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = (
        '{measure: "on", writes: sign_test, max_step_m: {C1: 5.0e-8}, max_total_m: {C1: 1.0e-7}}'
    )
    config = str(_config(tmp_path, policy))
    src = ["--why", "rung 3", "--src", "repo:docs/DESIGN.md"]
    assert main(["corrector", "--config", config, "measure", *src]) == 0
    assert main(["corrector", "--config", config, "nudge", "C1", "--nm", "20", *src]) == 2
    assert "--gui-idle" in capsys.readouterr().err
    nudge = ["corrector", "--config", config, "nudge", "C1", "--nm", "20", "--gui-idle"]
    assert main(nudge) == 2
    assert "needs --why" in capsys.readouterr().err
    assert main([*nudge, *src]) == 0
    assert main(["corrector", "--config", config, "undo", "--gui-idle", *src]) == 0
    out = capsys.readouterr().out
    assert "undoing #1" in out and "nothing outstanding" in out

    (run,) = (tmp_path / "runs").iterdir()
    entries = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    verdicts = ["n/a", "failed", "failed", "unverified", "unverified"]
    assert [e["verdict"] for e in entries] == verdicts
    assert entries[1]["column_changed"] == "no"
    nudge = entries[3]
    assert nudge["kind"] == "act" and nudge["tool"] == "autoacem corrector"
    assert [s["method"] for s in nudge["steps"]] == ["getInfo", "correctAberration"]
    saved = run / entries[0]["data"][0]
    assert json.loads(saved.read_text())["raw"]["aberrations"]["C1"] == pytest.approx(0.8e-9)

    (tmp_path / "STOP").write_text("operator", encoding="utf-8")
    assert main(["corrector", "--config", config, "measure", *src]) == 2
    assert "E-stop is engaged" in capsys.readouterr().err
    assert main(["corrector", "--config", config, "ledger"]) == 0  # readable under the E-stop


def test_wd_goes_in_mrad_on_the_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    policy = (
        '{measure: "on", writes: "on", semantics: compensate, '
        "max_step_m: {WD: 3.0e-3}, max_total_m: {WD: 1.0e-2}}"
    )
    config = str(_config(tmp_path, policy))
    args = ["--why", "step 6 of the procedure", "--src", "user:allow WD", "--gui-idle"]
    assert main(["corrector", "--config", config, "nudge", "WD", "--nm", "1", *args]) == 2
    assert "--mrad" in capsys.readouterr().err
    assert main(["corrector", "--config", config, "nudge", "WD", "--mrad", "1", "0.5", *args]) == 0
    out = capsys.readouterr().out
    assert "WD sent (+1.00, +0.50) mrad" in out and "WD (+1.00, +0.50) mrad" in out
    assert main(["corrector", "--config", config, "nudge", "WD", "--mrad", "4", *args]) == 2
    assert "4.000 mrad exceeds the 3.000 mrad" in capsys.readouterr().err


def test_a_rebase_forgets_the_writes_before_a_reload(tmp_path: Path) -> None:
    corrector, _ = _corrector(tmp_path, _ON)
    corrector.nudge("A1", (20e-9, 0.0), gui_idle=True)
    with pytest.raises(CorrectorRefused, match="ledger would stand at 40.00 nm"):
        corrector.nudge("A1", (20e-9, 0.0), gui_idle=True)
    entry = corrector.ledger.rebase("300kV-routine reloaded")  # the TEM UI reload resets the corrector
    assert entry["dropped"] == {"A1": [20e-9, 0.0]} and corrector.ledger.outstanding() == {}
    assert corrector.undo(gui_idle=True) is None  # a write before the reload is not undone
    corrector.nudge("A1", (20e-9, 0.0), gui_idle=True)  # the cap counts from the rebase
    assert corrector.ledger.outstanding() == {"A1": (20e-9, 0.0)}
    assert len(corrector.ledger.entries()) == 3
