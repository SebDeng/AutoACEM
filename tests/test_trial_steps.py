"""``autoacem trial`` (DESIGN §3.34): the record, the phase table, the authority, and the steps
that use only ``autoacem tem`` and the GUI, on the twin."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from autoacem.cli import _build_parser
from autoacem.config import SiteConfig, create_microscope
from autoacem.instrument.microscope import VALVES_CLOSED, VALVES_OPEN, OpticalMode
from autoacem.instrument.types import StagePosition
from autoacem.session import Session
from autoacem.tem.runner import TemSession
from autoacem.trial import cli, phases
from autoacem.trial.record import TrialRecord

REFERENCE = Path(__file__).resolve().parent / "reference"
SRC = ["user:test, the trial's steps on the twin"]


class _KeepOpen(TemSession):
    """One twin for a whole trial: each step closes its door, not the twin."""

    def close(self) -> None:
        self.door.close()


@pytest.fixture
def site(tmp_path):
    config = SiteConfig.model_validate(
        {
            "name": "trial-test",
            "backend": {"kind": "twin"},
            "tem": {"journal_root": str(tmp_path / "journal")},
            "gui": {"kind": "twin", "step_period_s": 0, "flash_settle_s": 0, "level_period_s": 0},
            "trial": {"flash_settle_s": 0},
        }
    )
    Session.create(tmp_path / "session", name="t", operator="test", site="test").close()
    mic = create_microscope(config)
    mic.set_optical_mode(OpticalMode.TEM)  # where a trial starts: Reset-Start leaves TEM
    mic.set_screen_inserted(True)  # on the column the screen is in for the LM looks
    return config, mic, tmp_path


def _ns(**kw) -> argparse.Namespace:
    kw.setdefault("src", SRC)
    kw.setdefault("trial", None)
    return argparse.Namespace(**kw)


def _new(config, tmp_path, number: int = 1, phase: str = "start"):
    args = _ns(number=number, session=str(tmp_path / "session"), driver="pytest", phase=phase)
    return cli.new_trial(args, config)


def _phase(config, name: str, override: str = ""):
    return cli.set_phase(_ns(name=name, why="the next phase", override=override), config)


def _step(site, name: str, **kw):
    config, mic, _ = site
    session = _KeepOpen(config, microscope=mic, hard_exit=False)
    return cli.run_step(name, _ns(**kw), config, session=session, sleep=lambda s: None)


def _rows(tmp_path, number: int = 1) -> list[dict]:
    path = tmp_path / "session" / ".autoacem" / "trials" / f"trial_{number}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _tem_names(row: dict) -> list[str]:
    return [a.get("tem") or a.get("gui") or a.get("corrector") for a in row["data"]["actions"]]


# -- level 1: the table, the record, the authority ------------------------------------------


def test_every_step_the_workflow_names_is_in_one_phase_and_close_is_everywhere() -> None:
    for phase in phases.PHASES:
        assert phases.allowed(phase, "close")
    assert phases.allowed("start", "reset") and not phases.allowed("start", "to-stem")
    assert phases.allowed("tune", "focus-pt") and phases.allowed("pt", "focus-pt")
    assert not phases.allowed(None, "reset")
    with pytest.raises(phases.PhaseRefused, match="allows: close, flash, look-lm, reset, start"):
        phases.check_step("start", "centre-lm")
    assert set(cli.STEPS) <= set().union(*phases.STEPS_BY_PHASE.values()) | phases.ALWAYS


@pytest.mark.parametrize(
    ("current", "new", "ok"),
    [
        (None, "start", True),
        ("start", "lamella", True),
        ("lamella", "lamella", True),
        ("pt", "close", True),
        ("start", "pt", False),
        ("tune", "pt", False),
        ("close", "start", False),
    ],
)
def test_phases_go_one_way(current, new, ok) -> None:
    if ok:
        phases.check_change(current, new)
    else:
        with pytest.raises(phases.PhaseRefused):
            phases.check_change(current, new)
        phases.check_change(current, new, override="the operator said so")


def test_a_new_trial_writes_the_old_head_and_a_pointer(site) -> None:
    config, _, tmp_path = site
    result = _new(config, tmp_path, 7)
    assert result.status == "ok" and result.phase == "start"
    head = _rows(tmp_path, 7)[0]
    assert head["step"] == "trial" and head["number"] == 7 and head["driver"] == "pytest"
    assert len(head["at"]) == 8 and "T" in head["at_iso"] and head["src"] == SRC
    assert _new(config, tmp_path, 7).status == "refused"  # one record per number
    assert cli.status(_ns(), config).lines[1].startswith("phase start: ")


def test_a_step_needs_a_trial_a_phase_and_an_authority(site) -> None:
    config, _mic, tmp_path = site
    assert _step(site, "reset").reason.startswith("reset: no current trial")
    assert _step(site, "close").status == "ok"  # close needs none
    _new(config, tmp_path)
    refused = _step(site, "to-stem")
    assert refused.status == "refused" and refused.column_changed == "no"
    assert _rows(tmp_path)[-1]["step"] == "refused"
    no_src = _step(site, "reset", src=[])
    assert "needs --src" in no_src.reason
    assert _phase(config, "pt").status == "refused"  # start -> pt skips a phase
    assert _phase(config, "pt", override="the lamella was found by hand").status == "ok"
    assert _rows(tmp_path)[-1]["why"].endswith("(override: the lamella was found by hand)")


def test_the_record_still_reads_in_trial_report(site) -> None:
    config, _, tmp_path = site
    _new(config, tmp_path)
    assert _step(site, "start").status == "ok"
    spec = importlib.util.spec_from_file_location(
        "trial_report", REFERENCE / "trial_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "session" / ".autoacem" / "trials" / "trial_1.jsonl"
    report = module.read_trial(path)
    assert report["t0"] == _rows(tmp_path)[1]["start"]
    assert report["valves_open"] and "t0" in report["steps"]


# -- level 2: each step on the twin ---------------------------------------------------------


def test_reset_brings_the_column_to_its_start(site) -> None:
    config, mic, tmp_path = site
    _new(config, tmp_path)
    mic.set_column_valves(True)
    mic.move_stage(StagePosition(x=250e-6, y=-120e-6, z=4e-6), relative=True)
    result = _step(site, "reset")
    assert result.status == "ok", result.reason
    x, y, z = result.stage_um
    assert abs(x) < 3 and abs(y) < 3 and abs(z) < 0.05
    assert result.moves == 2  # 250 um goes in two steps under the 195 cap
    assert mic.get_column_valves() == VALVES_CLOSED and mic.is_beam_blanked()
    assert mic.get_optical_mode() is OpticalMode.TEM
    assert result.lines[-1].startswith("gun: ") and "| advised bit: True" in result.lines[-1]
    row = _rows(tmp_path)[-1]
    assert row["step"] == "reset" and row["data"]["advised"] is True
    names = _tem_names(row)
    assert names[:4] == ["blank", "valves", "tilt", "tilt"]
    assert names[-4:] == ["detector", "optical-mode", "blank", "the gun panel"]


def test_a_flash_runs_with_the_valves_closed_and_leaves_them_so(site) -> None:
    config, mic, tmp_path = site
    _new(config, tmp_path)
    mic.set_column_valves(True)
    result = _step(site, "flash")
    assert result.status == "ok" and result.ran and result.advised is False
    assert result.lines[0] == "gun_flash: success"
    assert mic.get_column_valves() == VALVES_CLOSED


def test_a_flash_that_did_not_run_is_a_stop_said_so(site, monkeypatch) -> None:
    from autoacem.adapters.gui_twin import TwinGuiServer

    config, _mic, tmp_path = site
    _new(config, tmp_path)
    failed = '{"status": "failed", "reason": "the gun is not ready"}'

    def gun_flash(self, go=False, step=""):
        return "plan: flash the gun" if not go else failed

    monkeypatch.setattr(TwinGuiServer, "_tool_gun_flash", gun_flash)
    result = _step(site, "flash")
    assert result.status == "stop" and not result.ran
    assert result.lines[0].startswith("FLASH DID NOT RUN: gun_flash failed: the gun is not ready")
    assert _rows(tmp_path)[-1]["data"]["ran"] is False


def test_a_flash_waits_for_l3_and_gives_up(site, monkeypatch) -> None:
    from autoacem.adapters.gui_twin import TwinGuiServer

    config, mic, tmp_path = site
    _new(config, tmp_path)
    low = '{"max_level_now": "L2"}'
    monkeypatch.setattr(TwinGuiServer, "_tool_system_health", lambda self: low)
    config = config.model_copy(update={"gui": config.gui.model_copy(update={"level_wait_s": 0})})
    result = cli.run_step(
        "flash", _ns(), config, session=_KeepOpen(config, microscope=mic, hard_exit=False)
    )
    assert result.status == "failed" and "stayed at L2" in result.reason
    assert result.column_changed == "no"


def test_start_reloads_rebases_opens_and_looks(site) -> None:
    config, mic, tmp_path = site
    _new(config, tmp_path)
    result = _step(site, "start")
    assert result.status == "ok", result.reason
    assert result.lines[0].startswith("T0 ") and result.lines[1].endswith("rebased")
    assert mic.get_column_valves() == VALVES_OPEN and mic.is_beam_blanked()
    assert Path(result.look.png).is_file() and result.look.size_px == (1024, 1024)
    assert result.look.nm_per_px and result.look.nm_per_px > 100
    ledger = (tmp_path / "journal" / "corrector-ledger.jsonl").read_text(encoding="utf-8")
    assert json.loads(ledger.splitlines()[-1])["rebase"] is True
    t0 = _rows(tmp_path)[-1]
    assert t0["step"] == "t0" and t0["data"]["valves_open"] == result.valves_open
    log = (tmp_path / "journal" / "runs").glob("*/log.jsonl")
    entries = [json.loads(line) for f in log for line in f.read_text().splitlines()]
    gui = [e for e in entries if e.get("tool") == "autoacem trial gui"]
    assert [e["what"] for e in gui][:2] == ["wait for L3", "reload 300kV-routine"]
    assert all(e["src"] for e in entries)  # every action carries the authority


def test_start_stops_before_it_changes_anything_unless_the_vacuum_reads_ready(tmp_path) -> None:
    """The valves open only after the vacuum is read and reads Ready (DESIGN §3.37)."""
    config = SiteConfig.model_validate(
        {
            "name": "trial-test",
            "backend": {"kind": "twin", "vacuum_state": "Pumping"},
            "tem": {"journal_root": str(tmp_path / "journal")},
            "gui": {"kind": "twin", "step_period_s": 0, "flash_settle_s": 0, "level_period_s": 0},
            "trial": {"flash_settle_s": 0},
        }
    )
    Session.create(tmp_path / "session", name="t", operator="test", site="test").close()
    mic = create_microscope(config)
    mic.set_optical_mode(OpticalMode.TEM)
    mode = mic.get_objective_lens_mode()
    _new(config, tmp_path)
    result = _step((config, mic, tmp_path), "start")
    assert result.status == "stop" and "'Pumping', not Ready" in result.reason
    assert result.column_changed == "no"
    assert mic.get_column_valves() == VALVES_CLOSED and mic.get_objective_lens_mode() == mode
    assert not (tmp_path / "journal" / "corrector-ledger.jsonl").exists()  # no reload either


def test_centre_lm_turns_a_pixel_into_a_stage_move(site) -> None:
    config, mic, tmp_path = site
    _new(config, tmp_path, phase="lamella")
    before = mic.get_stage()
    result = _step(site, "centre-lm", u=600.0, v=400.0, nm_per_px=1260.0)
    after = mic.get_stage()
    # dx = (u - 512) * nm / 1000, dy = (512 - v) * nm / 1000, in um
    assert (after.x - before.x) * 1e6 == pytest.approx(110.88, abs=0.01)
    assert (after.y - before.y) * 1e6 == pytest.approx(141.12, abs=0.01)
    assert result.moves == 1
    far = _step(site, "centre-lm", u=900.0, v=512.0, nm_per_px=1260.0)
    assert far.moves == 3 and far.moved_um[0] == pytest.approx(488.88, abs=0.01)


def test_mag_lm_and_lamella(site) -> None:
    config, _mic, tmp_path = site
    _new(config, tmp_path, phase="lamella")
    result = _step(site, "mag-lm", mag="410", beam_m=1.5e-4)
    assert result.status == "ok" and Path(result.look.png).is_file()
    found = _step(site, "lamella", note="a rectangle off the post")
    assert found.lines[0].startswith("lamella: x ")
    assert _rows(tmp_path)[-1]["data"]["note"] == "a rectangle off the post"


def test_to_stem_switches_with_the_valves_closed_and_blanks_again(site) -> None:
    config, mic, tmp_path = site
    _new(config, tmp_path, phase="pt")
    mic.set_optical_mode(OpticalMode.TEM)
    mic.set_column_valves(True)
    result = _step(site, "to-stem")
    assert result.status == "ok", result.reason
    assert mic.get_optical_mode() is OpticalMode.STEM and mic.is_beam_blanked()
    assert mic.get_detector_gain("HAADF") == pytest.approx(33.0068)
    assert mic.get_column_valves() == VALVES_OPEN
    names = _tem_names(_rows(tmp_path)[-1])
    assert names.index("valves") < names.index("load the FEG register 300kV-STEM")
    assert names.index("load the FEG register 300kV-STEM") < names.index("optical-mode")


def test_park_and_close(site) -> None:
    config, mic, tmp_path = site
    _new(config, tmp_path, phase="zone")
    mic.set_optical_mode(OpticalMode.STEM)
    parked = _step(site, "park", x=0.55, y=0.45)
    assert parked.status == "ok" and parked.lines[0].startswith("parked at (0.550, 0.450)")
    assert mic.get_paused_probe_position() == pytest.approx((0.55, 0.45))
    closed = _step(site, "close")
    assert closed.lines == ["valves closed vacuum Ready blanked True"]


def test_the_e_stop_stops_a_step_before_anything_reaches_the_column(site) -> None:
    config, mic, tmp_path = site
    flag = tmp_path / "STOP"
    flag.write_text("operator", encoding="utf-8")
    config = config.model_copy(
        update={"tem": config.tem.model_copy(update={"stop_flag": flag})}
    )
    _new(config, tmp_path)
    mic.set_column_valves(True)
    session = _KeepOpen(config, microscope=mic, hard_exit=False)
    result = cli.run_step("reset", _ns(), config, session=session)
    assert result.status == "failed" and "E-stop is engaged" in result.reason
    assert mic.get_column_valves() == VALVES_OPEN  # nothing reached it


# -- the command line -----------------------------------------------------------------------


def test_the_command_line_parses_every_step() -> None:
    parser = _build_parser()
    args = parser.parse_args(["trial", "centre-lm", "600", "400", "1260", "--src", "user:x"])
    assert (args.trial_command, args.u, args.v, args.nm_per_px) == ("centre-lm", 600, 400, 1260)
    args = parser.parse_args(["trial", "mag-lm", "410", "1.5e-4"])
    assert (args.mag, args.beam_m) == ("410", 1.5e-4)
    assert parser.parse_args(["trial", "mag-lm", "1150"]).beam_m is None
    with pytest.raises(SystemExit):
        parser.parse_args(["trial", "park", "nan", "0.5"])
    positional = {
        "centre-lm": ["1", "2", "3"],
        "mag-lm": ["40"],
        "lamella": ["n"],
        "park": ["0.5"] * 2,
        "frame": ["247"],
        "goto": ["ref.npy", "--px", "600", "400"],
        "look-here": ["0.5"] * 2,
        "place-field": ["40", "-40"],
        "height": ["515", "520"],
    }
    for name in cli.STEPS:
        args = parser.parse_args(["trial", name, *positional.get(name, [])])
        assert args.trial_command == name


def test_a_step_prints_its_lines_then_one_json_line(site, capsys) -> None:
    config, _, tmp_path = site
    _new(config, tmp_path)
    code = cli._show(_step(site, "to-stem"))
    out = capsys.readouterr()
    assert code == cli.FAILED_EXIT
    last = out.out.strip().splitlines()[-1]
    assert json.loads(last)["status"] == "refused"
    assert "Nothing reached the column" in out.err


def test_the_record_class_reads_its_phase() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        record = TrialRecord.create(Path(tmp), 3, "x", src=SRC, phase="start")
        assert record.phase == "start"
        record.set_phase("lamella", previous="start", why="w", src=SRC)
        assert record.phase == "lamella" and record.number == 3
