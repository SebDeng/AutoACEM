"""``autoacem trial``'s package steps (DESIGN §3.34): the steps that call stemnav,
stemfocus, zonewalk and probetune, on canned replies (level 1) and on the twin with each
tool's own simulator (level 2)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from autoacem.cli import _build_parser
from autoacem.config import SiteConfig, create_microscope
from autoacem.instrument.microscope import OpticalMode
from autoacem.session import Session
from autoacem.tem.runner import TemSession
from autoacem.trial import cli, tools
from autoacem.trial.tools import ToolRefused, ToolReply

REFERENCE = Path(__file__).resolve().parent / "reference"
SRC = ["user:test, the package steps"]


class _KeepOpen(TemSession):
    """One twin for a whole trial: each step closes its door, not the twin."""

    def close(self) -> None:
        self.door.close()


def _config(tmp_path: Path, **trial) -> SiteConfig:
    sims = {
        name: {"backend": "sim", "state_dir": str(tmp_path / name), "seed": 1}
        for name in tools.TOOLS
    }
    return SiteConfig.model_validate(
        {
            "name": "trial-tools-test",
            "backend": {"kind": "twin"},
            "tem": {"journal_root": str(tmp_path / "journal")},
            "gui": {"kind": "twin", "step_period_s": 0, "flash_settle_s": 0, "level_period_s": 0},
            "trial": {**sims, "flash_settle_s": 0, "current_settle_s": 0, **trial},
        }
    )


@pytest.fixture
def site(tmp_path):
    config = _config(tmp_path)
    Session.create(tmp_path / "session", name="t", operator="test", site="test").close()
    mic = create_microscope(config)
    mic.set_optical_mode(OpticalMode.STEM)
    return config, mic, tmp_path


def _ns(**kw) -> argparse.Namespace:
    kw.setdefault("src", SRC)
    kw.setdefault("trial", None)
    return argparse.Namespace(**kw)


def _trial(config, tmp_path, phase: str) -> None:
    args = _ns(number=1, session=str(tmp_path / "session"), driver="pytest", phase=phase)
    assert cli.new_trial(args, config).status == "ok"


def _step(site, name: str, *, call_tool=None, **kw):
    config, mic, _ = site
    session = _KeepOpen(config, microscope=mic, hard_exit=False)
    return cli.run_step(
        name, _ns(**kw), config, session=session, sleep=lambda s: None, call_tool=call_tool
    )


def _rows(tmp_path) -> list[dict]:
    path = tmp_path / "session" / ".autoacem" / "trials" / "trial_1.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _journal(tmp_path) -> list[dict]:
    out = []
    for path in sorted((tmp_path / "journal").rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if isinstance(entry, dict) and "seq" in entry:
                out.append(entry)
    return out


class Canned:
    """A tool runner that answers from a script, and remembers what it was asked."""

    def __init__(self, *replies: tuple[str, str, dict]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, tool: str, argv: list[str]) -> ToolReply:
        self.calls.append((tool, argv))
        want_tool, want_command, result = self.replies.pop(0)
        assert (tool, argv[0]) == (want_tool, want_command), (tool, argv)
        return ToolReply(tool, argv, 0 if result.get("status") == "done" else 2, result)

    @property
    def commands(self) -> list[str]:
        return [f"{tool} {argv[0]}" for tool, argv in self.calls]


GATE_OK = ("probetune", "measure", {"status": "done", "state": {"FWHM": [20.0, 0.0],
           "C1": [1e-8, 0.0], "A1": [3e-9, 4e-9]}, "final_d50_pm": 140.0})
GATE_WIDE = ("probetune", "measure", {"status": "done", "state": {"FWHM": [30.0, 0.0]}})
GOAL = ("probetune", "tune", {"status": "done", "reason": "goal reached: D50 78.2 pm <= 90.0 pm",
        "standard": 1, "writes": 3, "minutes": 4.2, "checks": {"d50_pm": 81.0}, "run": "full_1"})
MISSED = ("probetune", "tune", {"status": "done", "reason": "no gain: D50 120 pm after 6 rounds",
          "standard": 2, "writes": 5, "minutes": 9.0, "checks": {"d50_pm": 118.0}})
NEVER = ("probetune", "tune", {"status": "done", "reason": "stop: the terms this tune never "
         "writes (S3, B4) alone hold the D50 at 110 pm"})
FOCUS = ("stemfocus", "focus", {"status": "done", "reason": "", "rulers_differ_m": 3e-9,
         "stands": {"near_focus": True, "objective_m": -2.2e-8, "z_m": 1.2e-6, "frames": 9}})


# -- level 1: the arguments, the refusals, the logic ---------------------------------------


def _policy(tmp_path: Path, stop_file: Path | None) -> Path:
    """A local policy that names a stop file: each tool reads its own keys, and all take it."""
    path = tmp_path / f"policy-{stop_file.name if stop_file else 'none'}.toml"
    lines = ["[policy]"]
    if stop_file is not None:
        lines.append(f"stop_file = {json.dumps(str(stop_file))}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _column_config(tmp_path: Path, policy: Path, flag: Path | None) -> SiteConfig:
    column = {"backend": "column", "policy": str(policy)}
    return SiteConfig.model_validate(
        {
            "name": "column",
            "backend": {"kind": "autoscript", "host": "192.0.2.1"},
            "corrector": {"host": "192.0.2.2"},
            "tem": {"journal_root": str(tmp_path / "journal"), "stop_flag": flag},
            "trial": {name: column for name in ("stemnav", "stemfocus", "probetune")},
        }
    )


def test_the_arguments_are_the_ones_steps_ps1_gave() -> None:
    config = _config(Path("/tmp/x"))
    argv = tools.argv_for(config, "stemfocus", "focus", ["--from", "medium"])
    assert argv[:3] == ["focus", "--backend", "sim"] and argv[-3:] == ["--from", "medium", "--json"]
    argv = tools.argv_for(config, "probetune", "measure", ["c1a1"], ledger=Path("L"))
    assert "--json" not in argv and "--ledger" not in argv  # the simulator keeps its own
    argv = tools.argv_for(config, "probetune", "tune", ["--mode", "full"], started_by="me")
    assert argv[-3:] == ["--started-by", "me", "--json"]


def test_a_column_tool_needs_the_e_stop_flag_in_its_policy(tmp_path) -> None:
    flag = tmp_path / "STOP"
    good = _column_config(tmp_path, _policy(tmp_path, flag), flag)
    argv = tools.argv_for(good, "probetune", "tune", [], ledger=tmp_path / "ledger.jsonl")
    i = argv.index("--backend")
    assert argv[i : i + 6] == ["--backend", "ceos", "--host", "192.0.2.2", "--port", "7072"]
    assert argv[argv.index("--autoscript-host") + 1] == "192.0.2.1"
    assert argv[argv.index("--ledger") + 1] == str(tmp_path / "ledger.jsonl")
    for name in ("stemnav", "stemfocus"):
        tools.check(good, name)
    with pytest.raises(ToolRefused, match="would not stop it"):
        tools.check(_column_config(tmp_path, _policy(tmp_path, tmp_path / "other"), flag), "stemfocus")
    with pytest.raises(ToolRefused, match="names stop_file none"):
        tools.check(_column_config(tmp_path, _policy(tmp_path, None), flag), "stemfocus")
    with pytest.raises(ToolRefused, match="stop_flag is not configured"):
        tools.check(_column_config(tmp_path, _policy(tmp_path, flag), None), "stemfocus")
    with pytest.raises(ToolRefused, match="trial.zonewalk is not configured"):
        tools.check(good, "zonewalk")


def test_a_simulator_runs_only_on_the_twin_and_a_column_never_on_it(tmp_path) -> None:
    sim = {"backend": "sim"}
    real = SiteConfig.model_validate(
        {"name": "x", "backend": {"kind": "autoscript", "host": "h"}, "trial": {"stemnav": sim}}
    )
    with pytest.raises(ToolRefused, match="report what a simulator did"):
        tools.check(real, "stemnav")
    twin = _config(tmp_path, stemnav={"backend": "column", "policy": "p.toml"})
    with pytest.raises(ToolRefused, match="the site's backend is the twin"):
        tools.check(twin, "stemnav")
    with pytest.raises(ValueError, match="needs the tool's local policy"):
        _config(tmp_path, stemnav={"backend": "column"})


def test_an_unconfigured_tool_is_refused_before_anything_is_sent(site) -> None:
    config, mic, tmp_path = site
    config = config.model_copy(
        update={"trial": config.trial.model_copy(update={"stemfocus": None})}
    )
    _trial(config, tmp_path, "pt")
    canned = Canned()
    session = _KeepOpen(config, microscope=mic, hard_exit=False)
    result = cli.run_step("focus-pt", _ns(start=None), config, session=session, call_tool=canned)
    assert result.status == "refused" and result.column_changed == "no"
    assert "trial.stemfocus is not configured" in result.reason and canned.calls == []


def test_the_e_stop_stops_a_tool_before_it_is_called(site) -> None:
    config, mic, tmp_path = site
    flag = tmp_path / "STOP"
    flag.write_text("operator", encoding="utf-8")
    config = config.model_copy(update={"tem": config.tem.model_copy(update={"stop_flag": flag})})
    _trial(config, tmp_path, "pt")
    canned = Canned()
    session = _KeepOpen(config, microscope=mic, hard_exit=False)
    result = cli.run_step("frame", _ns(fov_nm=247.0), config, session=session, call_tool=canned)
    assert result.status == "failed" and "E-stop is engaged" in result.reason
    assert canned.calls == []


def test_the_gate_refuses_a_wide_probe_and_runs_no_tune(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "tune")
    canned = Canned(GATE_WIDE)
    result = _step(site, "tune-probe", call_tool=canned)
    assert result.status == "stop" and result.gated and result.gate_fwhm_px == 30.0
    assert canned.commands == ["probetune measure"]
    assert "STOP: the probe is 30.0 px, outside 15-25" in result.lines[2]
    assert result.lines[0] == "tableau exposure 0.5 s" and result.lines[-1] == "tableau exposure 0.7 s"
    assert result.exposure_restored
    assert _rows(tmp_path)[-1]["data"]["refused"] == "probe 30.0 px"


def test_a_tune_that_reaches_the_goal_logs_the_row_steps_ps1_logged(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "tune")
    canned = Canned(GATE_OK, GOAL)
    result = _step(site, "tune-probe", call_tool=canned)
    assert result.status == "ok" and result.goal and not result.gated
    tune_args = canned.calls[1][1]
    for flag in ("--c1a1-follow", "--goal-pm", "--verify-n", "--gui-idle", "--exposure-set"):
        assert flag in tune_args
    assert tune_args[tune_args.index("--goal-pm") + 1] == "90.0"
    assert result.lines[1] == "gate: FWHM 20.0 px C1 10.0 nm A1 5.0 nm D50 140.0 pm"
    row = _rows(tmp_path)[-1]
    assert row["step"] == "tune"
    assert {k: row["data"][k] for k in ("status", "standards", "writes", "check_pm", "gate_fwhm")} == {
        "status": "done", "standards": 1, "writes": 3, "check_pm": 81.0, "gate_fwhm": 20.0
    }
    assert [a["tool"] for a in row["data"]["actions"] if "tool" in a] == [
        "probetune measure", "probetune tune"
    ]


def test_the_exposure_goes_back_even_when_the_tune_breaks_off(site) -> None:
    config, _mic, tmp_path = site
    _trial(config, tmp_path, "tune")

    def broken(tool, argv):
        if argv[0] == "tune":
            raise RuntimeError("the gateway went away")
        return Canned(GATE_OK)(tool, argv)

    result = _step(site, "tune-probe", call_tool=broken)
    assert result.status == "failed" and "the gateway went away" in result.reason
    gui_whats = [e["what"] for e in _journal(tmp_path) if e.get("tool") == "autoacem trial gui"]
    assert gui_whats[-1] == "tableau exposure 0.7 s"


def test_the_ladder_retunes_then_reloads_and_tunes(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "tune")
    canned = Canned(GATE_OK, MISSED, GATE_OK, MISSED, FOCUS, GATE_OK, GOAL)
    result = _step(site, "tune-ladder", call_tool=canned)
    assert result.status == "ok"
    assert result.tries == ["tune: missed", "retune: missed", "reload: goal"]
    assert result.lines[-1] == "LADDER DONE after 3 tune(s): tune: missed; retune: missed; reload: goal"
    steps = [r["step"] for r in _rows(tmp_path)[1:]]
    assert steps == ["tune", "tune", "focus", "reload", "tune", "ladder"]
    reload_row = _rows(tmp_path)[4]
    names = [a.get("gui") or a.get("corrector") for a in reload_row["data"]["actions"]]
    assert names == ["wait for L3", "reload 300kV-routine", "rebase"]


def test_the_ladder_skips_the_retune_on_the_terms_it_never_writes(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "tune")
    canned = Canned(GATE_OK, NEVER, FOCUS, GATE_OK, GOAL)
    result = _step(site, "tune-ladder", call_tool=canned)
    assert result.tries == ["tune: missed", "reload: goal"]


def test_the_ladder_focuses_again_after_the_gate_refuses(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "tune")
    canned = Canned(GATE_WIDE, FOCUS, GATE_OK, GOAL)
    result = _step(site, "tune-ladder", call_tool=canned)
    assert result.tries == ["tune: gate", "retune: goal"]
    assert canned.calls[1][1][canned.calls[1][1].index("--from") + 1] == "fine"


def test_the_ladder_ends_with_a_person(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "tune")
    canned = Canned(
        GATE_OK, MISSED, GATE_OK, MISSED, FOCUS, GATE_OK, MISSED, FOCUS, GATE_OK, MISSED
    )
    result = _step(site, "tune-ladder", call_tool=canned)
    assert result.status == "stop" and result.person
    assert result.lines[-1].startswith("LADDER STOP: two tunes and two reloads missed the goal")
    assert _rows(tmp_path)[-1]["data"] == {
        "tries": ["tune: missed", "retune: missed", "reload: missed", "reload: missed"],
        "person": True,
        "actions": [],
    }


def test_the_ladder_stops_when_the_tool_refuses_instead_of_reloading(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "tune")
    refused = ("probetune", "tune", {"status": "refused", "reason": "policy.writes: off"})
    canned = Canned(GATE_OK, refused)
    result = _step(site, "tune-ladder", call_tool=canned)
    assert result.status == "refused" and result.person
    assert canned.commands == ["probetune measure", "probetune tune"]  # no reload


def test_place_field_steps_back_toward_the_centre(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "image")
    frame = ("stemnav", "frame", {"status": "done", "reference": "/r/ref.npy"})
    goto = ("stemnav", "goto", {"status": "done", "reason": "arrived", "arrived": True})
    canned = Canned(frame, goto)
    result = _step(site, "place-field", call_tool=canned, lx=139.6, ly=-460.9, back=None)
    assert result.status == "ok" and result.target_nm == pytest.approx((99.6, -420.9))
    argv = canned.calls[1][1]
    assert argv[argv.index("--nm") + 1 : argv.index("--nm") + 3] == [repr(99.6), repr(-420.9)]
    assert canned.calls[0][1][canned.calls[0][1].index("--fov-nm") + 1] == "5560.0"
    row = _rows(tmp_path)[-1]
    assert row["step"] == "place" and row["data"]["target_nm"] == pytest.approx([99.6, -420.9])
    canned = Canned(frame, goto)
    result = _step(site, "place-field", call_tool=canned, lx=0.0, ly=10.0, back=None)
    assert result.target_nm == pytest.approx((0.0, -30.0))  # the script's sign: 0 stays


def test_a_tool_failure_says_the_column_may_have_changed(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "pt")
    canned = Canned(("stemnav", "goto", {"status": "stopped", "reason": "the move went the wrong way"}))
    result = _step(site, "goto", call_tool=canned, ref="/r/ref.npy", px=[600.0, 400.0], nm=None)
    assert result.status == "stop" and result.column_changed == "maybe"
    entry = _journal(tmp_path)[-1]
    assert entry["tool"] == "autoacem trial stemnav" and entry["column_changed"] == "maybe"
    assert entry["src"][0]["ref"] and entry["verdict"] == "failed"
    canned = Canned(("stemnav", "goto", {"status": "refused", "reason": "policy.moves: off"}))
    result = _step(site, "goto", call_tool=canned, ref="/r/ref.npy", px=None, nm=[5.0, 6.0])
    assert result.status == "refused" and result.column_changed == "no"


def test_a_tool_runs_in_process_and_its_refusal_is_read(tmp_path) -> None:
    reply = tools.call("probetune", ["measure", "c1a1", "--backend", "sim", "--host", "h"])
    assert reply.status == "refused" and "takes no --host" in reply.reason
    reply = tools.call("stemnav", ["frame", "--backend", "sim", "--json"])
    assert reply.status == "refused" and "usage" in reply.reason


# -- level 2: each step on the twin and the tool's simulator --------------------------------


def test_frame_then_goto_on_stemnav_s_simulator(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "pt")
    frame = _step(site, "frame", fov_nm=5560.0)
    assert frame.status == "ok" and frame.reference and Path(frame.png).is_file()
    assert frame.px == (1024, 1024) and frame.lines[0].startswith("frame: done a reference")
    goto = _step(site, "goto", ref=frame.reference, px=None, nm=[300.0, -200.0])
    assert goto.status == "ok" and goto.arrived and goto.lines[0].startswith("goto: done | ")
    entries = [e for e in _journal(tmp_path) if e.get("tool") == "autoacem trial stemnav"]
    assert [e["what"].split()[1] for e in entries] == ["frame", "goto"]
    assert all(Path(e["record"]).is_file() for e in entries)


def test_focus_pt_on_stemfocus_s_simulator(site) -> None:
    config, mic, tmp_path = site
    _trial(config, tmp_path, "pt")
    result = _step(site, "focus-pt", start=None)
    assert result.status == "ok" and result.near is True and result.start == "medium"
    assert result.lines[1].startswith("focus: done near True objective ")
    row = _rows(tmp_path)[-1]
    assert row["step"] == "focus"
    assert set(row["data"]) == {"probe_pa", "near", "objective_nm", "z_um", "rulers_nm", "actions"}
    assert mic.is_beam_blanked()


def test_tune_probe_on_probetune_s_simulator(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "tune")
    result = _step(site, "tune-probe")
    assert result.tool_status == "done" and result.gate_fwhm_px == 20.0
    assert result.rounds and Path(result.record).is_file()
    assert result.status == ("ok" if result.goal else "stop")


def test_tilt_zone_and_look_here_on_zonewalk_s_simulator(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "zone")
    tilt = _step(site, "tilt-zone", current_pa=None)
    assert tilt.status == "ok" and tilt.look_spot_nm is not None
    assert tilt.last_look and tilt.last_look.endswith(".npy") and Path(tilt.last_look).is_file()
    assert Path(tilt.last_look).parent.name == f"{Path(tilt.record).stem}_frames"
    row = _rows(tmp_path)[-1]
    assert row["step"] == "tilt" and row["data"]["look_spot"] == list(tilt.look_spot_nm)
    assert row["data"]["steps"] == len(row["data"]["misses"])
    look = _step(site, "look-here", x=0.5, y=0.5, current_pa=50.0)
    assert look.status == "ok" and look.look.get("verdict")
    assert look.lines[0].startswith("look (0.5, 0.5): done | ")
    argv_pa = [e for e in _journal(tmp_path) if e.get("tool") == "autoacem trial zonewalk"][-1]
    assert "--current-pa 50.0" in argv_pa["cmd"]


def test_place_field_on_stemnav_s_simulator_and_the_record_reads(site) -> None:
    config, _, tmp_path = site
    _trial(config, tmp_path, "image")
    result = _step(site, "place-field", lx=139.6, ly=-460.9, back=None)
    assert result.status == "ok" and result.arrived
    spec = importlib.util.spec_from_file_location(
        "trial_report", REFERENCE / "trial_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.read_trial(tmp_path / "session" / ".autoacem" / "trials" / "trial_1.jsonl")
    assert report["data"]["place"]["target_nm"] == pytest.approx([99.6, -420.9])
    assert report["data"]["place"]["status"] == "done"


# -- the command line -----------------------------------------------------------------------


def test_the_command_line_takes_the_package_steps_arguments() -> None:
    parser = _build_parser()
    args = parser.parse_args(["trial", "goto", "ref.npy", "--nm", "300", "-200"])
    assert (args.ref, args.nm, args.px) == ("ref.npy", [300.0, -200.0], None)
    with pytest.raises(SystemExit):
        parser.parse_args(["trial", "goto", "ref.npy", "--px", "1", "2", "--nm", "3", "4"])
    with pytest.raises(SystemExit):
        parser.parse_args(["trial", "goto", "ref.npy"])
    assert parser.parse_args(["trial", "focus-pt", "--from", "fine"]).start == "fine"
    assert parser.parse_args(["trial", "focus-pt"]).start is None
    args = parser.parse_args(["trial", "look-here", "0.25", "0.75", "--current-pa", "40"])
    assert (args.x, args.y, args.current_pa) == (0.25, 0.75, 40.0)
    args = parser.parse_args(["trial", "place-field", "139.6", "-460.9", "--back", "30"])
    assert (args.lx, args.ly, args.back) == (139.6, -460.9, 30.0)
