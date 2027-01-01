"""The contract of an agent tool: refusals, one JSON object, no prompts, the column's door, Windows."""

from __future__ import annotations

import _thread
import ast
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import stemfocus
from stemfocus.backends.column import AutoScriptColumn
from stemfocus.backends.sim import SimColumn, scenario_with
from stemfocus.cli import _interruptible, main
from stemfocus.driver import StopSignal
from stemfocus.errors import RunFailed
from stemfocus.profile import Profile, ProfileError
from stemfocus.record import read_events
from stemfocus.session import DriverBusy, DriverLock, Paths, preflight, run_focus

_SOURCE = Path(stemfocus.__file__).parent
_STDLIB = set(sys.stdlib_module_names)
_LOCAL = """
[policy]
drive = "on"
host = "somewhere"
z_window_m = 3.5e-6
max_run_dose_e_per_a2 = 2000.0
"""


def _one_json(text: str) -> dict[str, Any]:
    """Exactly one JSON object, and nothing else around it."""
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 1, text
    out = json.loads(lines[0])
    assert isinstance(out, dict)
    return out


# -- stands alone ---------------------------------------------------------------------------------


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_the_core_needs_only_the_stdlib_and_numpy() -> None:
    allowed = _STDLIB | {"numpy", "stemfocus", "autoscript_tem_microscope_client"}
    for path in _SOURCE.rglob("*.py"):
        assert _imports(path) <= allowed, (path, _imports(path) - allowed)


def test_it_imports_nothing_from_its_neighbours_and_runs_with_none_of_them(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "from stemfocus.cli import main\n"
        f"status = main(['focus', '--backend', 'sim', '--json', '--state-dir', {str(tmp_path)!r}])\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('PySide6', 'autoacem', 'autoacem_optics', 'probetune', 'scipy')]\n"
        "assert status == 0 and not bad, (status, bad)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-800:]


def test_no_window_and_no_prompt_anywhere_in_the_source() -> None:
    for path in _SOURCE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "input(" not in text, path
        assert "PySide" not in text.replace("no PySide", ""), path


# -- the command line -----------------------------------------------------------------------------


def test_focus_prints_one_json_object_and_exits_zero(tmp_path: Path, capsys) -> None:
    code = main(["focus", "--backend", "sim", "--json", "--state-dir", str(tmp_path), "--seed", "1"])
    out = _one_json(capsys.readouterr().out)
    assert code == 0
    assert out["status"] == "done" and out["near_focus"] is True
    assert Path(out["record"]).exists()
    assert out["stands"]["beam_closed"] is True


def test_every_command_needs_a_backend_and_none_defaults_to_a_column(tmp_path: Path, capsys) -> None:
    for command in (["focus"], ["status"], ["report"]):
        code = main([*command, "--json", "--state-dir", str(tmp_path)])
        out = _one_json(capsys.readouterr().out)
        assert code == 2
        assert out["status"] == "refused" and "--backend" in out["reason"]


def test_status_reads_only_and_says_what_is_true(tmp_path: Path, capsys) -> None:
    code = main(["status", "--backend", "sim", "--json", "--state-dir", str(tmp_path)])
    out = _one_json(capsys.readouterr().out)
    assert code == 0 and out["status"] == "ready"
    assert {c["name"] for c in out["checks"]} >= {"policy", "STEM mode", "column valves open"}
    assert out["column"]["blanked"] is True
    assert not list((tmp_path / "sim").glob("runs/*/*.jsonl"))


def test_status_tells_the_stop_file_and_the_last_run(tmp_path: Path, capsys) -> None:
    assert main(["focus", "--backend", "sim", "--json", "--state-dir", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["status", "--backend", "sim", "--json", "--state-dir", str(tmp_path)]) == 0
    out = _one_json(capsys.readouterr().out)
    assert out["stop_file"].endswith("STOP")
    assert out["last_run"]["status"] == "done"


def test_report_reads_the_newest_record_or_the_one_named(tmp_path: Path, capsys) -> None:
    base = ["--backend", "sim", "--state-dir", str(tmp_path)]
    assert main(["report", *base, "--json"]) == 2
    assert "no run" in _one_json(capsys.readouterr().out)["reason"]
    assert main(["focus", *base, "--json"]) == 0
    record = _one_json(capsys.readouterr().out)["record"]
    assert main(["report", *base, "--json"]) == 0
    newest = _one_json(capsys.readouterr().out)
    assert newest["record"] == record and newest["frames"] == 11
    assert main(["report", record, *base]) == 0
    text = capsys.readouterr().out
    assert "near focus" in text and "what stands" in text and "sweep" in text


def test_report_on_a_record_with_no_end_says_so(tmp_path: Path, capsys) -> None:
    path = tmp_path / "cut.jsonl"
    path.write_text('{"event": "start", "run": "x"}\n{"event": "frame"', encoding="utf-8")
    assert main(["report", str(path), "--backend", "sim", "--json"]) == 0
    assert _one_json(capsys.readouterr().out)["status"] == "unfinished"


def test_a_record_is_strict_json_with_no_nan_or_infinity(run_sim) -> None:
    # Nearly all saturated, past the bar on purpose: the sweep's score cannot be read at all.
    result, _ = run_sim(start="fine", z_m=0.0, objective_m=30e-9, saturate=0.15)
    for line in Path(result["record"]).read_text(encoding="utf-8").splitlines():
        json.loads(line, parse_constant=lambda bad: pytest.fail(f"{bad} in a record"))


def test_a_report_takes_a_score_the_run_could_not_read(tmp_path: Path, capsys) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(
        '{"event": "sweep", "centre_m": 1e-8, "peak_m": null, "bracketed": false, "contrast": null, '
        '"texture_at_best": null}\n{"event": "end", "status": "failed", "reason": "no peak"}\n',
        encoding="utf-8",
    )
    assert main(["report", str(path), "--backend", "sim"]) == 0
    assert "unread" in capsys.readouterr().out


def test_a_stop_file_refuses_through_the_command_line(tmp_path: Path, capsys) -> None:
    flag = tmp_path / "sim" / "STOP"
    flag.parent.mkdir(parents=True)
    flag.write_text("", encoding="utf-8")
    code = main(["focus", "--backend", "sim", "--json", "--state-dir", str(tmp_path)])
    out = _one_json(capsys.readouterr().out)
    assert code == 2 and out["status"] == "refused" and "stop file" in out["reason"]
    assert out["stands"]["frames"] == 0


def test_a_failure_is_exit_two_and_still_one_object(tmp_path: Path, capsys) -> None:
    scenario = tmp_path / "flat.toml"
    scenario.write_text('[scenario]\nfeatureless = true\n[policy]\nz_window_m = 3.5e-6\n'
                        'max_run_dose_e_per_a2 = 2000.0\ndrive = "on"\n', encoding="utf-8")
    code = main(["focus", "--backend", "sim", "--json", "--state-dir", str(tmp_path / "s"),
                 "--scenario", str(scenario)])
    out = _one_json(capsys.readouterr().out)
    assert code == 2 and out["status"] == "failed"


def test_a_scenarios_unknown_key_is_refused(tmp_path: Path, capsys) -> None:
    scenario = tmp_path / "typo.toml"
    scenario.write_text("[scenario]\nfeaturless = true\n", encoding="utf-8")
    code = main(["focus", "--backend", "sim", "--json", "--state-dir", str(tmp_path / "s"),
                 "--scenario", str(scenario)])
    out = _one_json(capsys.readouterr().out)
    assert code == 2 and "featurless" in out["reason"]


def test_the_simulator_takes_no_policy(tmp_path: Path, capsys) -> None:
    local = tmp_path / "local.toml"
    local.write_text(_LOCAL, encoding="utf-8")
    code = main(["focus", "--backend", "sim", "--json", "--state-dir", str(tmp_path),
                 "--policy", str(local)])
    assert code == 2 and "no --policy" in _one_json(capsys.readouterr().out)["reason"]


def test_a_column_takes_no_scenario(tmp_path: Path, capsys) -> None:
    code = main(["focus", "--backend", "column", "--json", "--state-dir", str(tmp_path),
                 "--scenario", "sim_pt_cap"])
    assert code == 2 and "--backend column" in _one_json(capsys.readouterr().out)["reason"]


def test_the_shipped_policy_refuses_a_column_and_connects_to_nothing(tmp_path: Path, capsys) -> None:
    code = main(["focus", "--backend", "column", "--json", "--state-dir", str(tmp_path)])
    out = _one_json(capsys.readouterr().out)
    assert code == 2 and out["status"] == "refused"
    for said in ("policy.drive = off", "Z window", "dose budget", "no connection was made"):
        assert said in out["reason"]
    assert out["stands"]["frames"] == 0
    assert read_events(Path(out["record"]))[-1]["status"] == "refused"


def test_status_on_a_column_with_the_shipped_policy_says_why_not(tmp_path: Path, capsys) -> None:
    assert main(["status", "--backend", "column", "--json", "--state-dir", str(tmp_path)]) == 2
    out = _one_json(capsys.readouterr().out)
    assert out["status"] == "not ready"
    assert {c["name"] for c in out["checks"] if not c["ok"]} >= {"policy", "Z window", "dose budget"}
    budget = next(c for c in out["checks"] if c["name"] == "dose budget")
    assert "without a walk" in budget["detail"]  # the window sets the walk, and nobody has stated it


def test_the_simulators_files_never_mix_with_a_columns(tmp_path: Path, capsys) -> None:
    assert main(["focus", "--backend", "sim", "--json", "--state-dir", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["report", "--backend", "column", "--json", "--state-dir", str(tmp_path)]) == 2
    assert "no run" in _one_json(capsys.readouterr().out)["reason"]


# -- profiles -------------------------------------------------------------------------------------


def test_the_shipped_profile_holds_what_was_measured_and_no_address(shipped: Profile) -> None:
    assert shipped.policy.drive == "off"
    assert shipped.policy.host is None
    assert shipped.policy.z_window_m is None
    assert shipped.policy.max_run_dose_e_per_a2 is None
    assert shipped.policy.objective_limit_m == pytest.approx(500e-9)
    assert shipped.fine.slope == 0.0407
    assert shipped.coarse.slope == 0.0238
    for path in (_SOURCE / "profiles").glob("*.toml"):
        assert not re.search(r"\d+\.\d+\.\d+\.\d+", path.read_text(encoding="utf-8")), path


def test_a_local_policy_turns_it_on_and_only_the_policy(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text(_LOCAL, encoding="utf-8")
    p = Profile.load("acem_spectra_ultra_300kv", policy=local)
    assert p.policy.drive == "on" and p.policy.objective_limit_m == pytest.approx(500e-9)
    local.write_text("[fine]\nslope = 9.0\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="holds .policy. and .dose."):
        Profile.load("acem_spectra_ultra_300kv", policy=local)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"typo": {}}, "unknown profile section"),
        ({"frame": {"size": 1024}}, "unknown .frame. key"),
        ({"policy": {"z_windo_m": 1e-6}}, "unknown .policy. key"),
        ({"policy": {"drive": "yes"}}, "policy.drive is off or on"),
        ({"policy": {"z_window_m": -1.0}}, "policy.z_window_m is positive"),
        ({"fine": {"slope": 0.04}}, "missing"),
    ],
)
def test_a_profile_that_cannot_be_used_says_why(shipped: Profile, change: dict, match: str) -> None:
    import tomllib

    text = (_SOURCE / "profiles" / "acem_spectra_ultra_300kv.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    for section, value in change.items():
        if section in data and section not in ("fine",):
            data[section] = {**data[section], **value}
        else:
            data[section] = value
    with pytest.raises(ProfileError, match=match):
        Profile.from_dict(data)


def test_a_prior_too_small_to_break_the_far_tie_is_refused() -> None:
    import tomllib

    text = (_SOURCE / "profiles" / "acem_spectra_ultra_300kv.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    data["medium"]["texture_radius_m"] = 0.15e-6
    with pytest.raises(ProfileError, match="far tie"):
        Profile.from_dict(data)


# -- the column's door, on a fake client ----------------------------------------------------------


class _Blanker:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.is_beam_blanked = True

    def blank(self) -> None:
        self.log.append("blank")
        self.is_beam_blanked = True

    def unblank(self) -> None:
        self.log.append("unblank")
        self.is_beam_blanked = False


class _Stem:
    def __init__(self, log: list[str]) -> None:
        self.objective = type("O", (), {})()
        self.objective.defocus = 40e-9


class _Focusing:
    def __init__(self, log: list[str]) -> None:
        self.stem = _Stem(log)


class _Optics:
    def __init__(self, log: list[str], mode: str) -> None:
        self.blanker = _Blanker(log)
        self.focusing = _Focusing(log)
        self.scan_field_of_view = 2.47e-7
        self.optical_mode = mode


class _Stage:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.position = type("P", (), {"x": 1e-6, "y": 2e-6, "z": 0.5e-6})()

    def relative_move(self, move: Any) -> None:
        self.log.append(f"relative_move z={move.z}")
        self.position.z += move.z

    def get_axis_limits(self, axis: str) -> Any:
        return type("L", (), {"min": -375e-6, "max": 375e-6})()


class _Acquisition:
    def __init__(self, log: list[str], blanker: _Blanker) -> None:
        self.log = log
        self.blanker = blanker

    def acquire_stem_images(self, names: list[str], size: int, dwell: float) -> list[Any]:
        self.log.append(f"acquire {names} {size} {dwell}")
        self.blanker.is_beam_blanked = False  # what a real frame does
        image = type("I", (), {"data": np.full((size, size), 1000, dtype=np.uint16)})()
        return [image]


class _Client:
    def __init__(self, *, mode: str = "Stem", valves: str = "Opened", state: str = "Inserted") -> None:
        self.log: list[str] = []
        self.optics = _Optics(self.log, mode)
        self.specimen = type("S", (), {"stage": _Stage(self.log)})()
        self.acquisition = _Acquisition(self.log, self.optics.blanker)
        self.vacuum = type(
            "V", (), {"state": "Ready", "column_valves": type("C", (), {"state": valves})()}
        )()
        detector = type("D", (), {"insertion_state": state})()
        self.detectors = type("Ds", (), {"get_scanning_detector": lambda _s, _n: detector})()


def _on(tmp_path: Path) -> Profile:
    local = tmp_path / "local.toml"
    local.write_text(_LOCAL, encoding="utf-8")
    return Profile.load("acem_spectra_ultra_300kv", policy=local)


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"mode": "Tem"}, "STEM mode"),
        ({"valves": "Closed"}, "column valves open"),
        ({"state": "Retracted"}, "HAADF inserted"),
    ],
)
def test_a_column_not_ready_is_refused_before_any_dose(tmp_path: Path, kwargs: dict, name: str) -> None:
    client = _Client(**kwargs)
    column = AutoScriptColumn("unused", client=client)
    result = run_focus(column, _on(tmp_path), Paths.under(tmp_path, "column"))
    assert result["status"] == "refused" and name in result["refusals"]
    assert client.log == []  # no frame, no move, no blank: nothing went out


def test_a_limit_nobody_stated_is_refused_and_named(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\ndrive = "on"\nhost = "somewhere"\n', encoding="utf-8")
    profile = Profile.load("acem_spectra_ultra_300kv", policy=local)
    client = _Client()
    result = run_focus(AutoScriptColumn("unused", client=client), profile, Paths.under(tmp_path, "column"))
    assert result["status"] == "refused"
    assert {"Z window", "dose budget"} <= set(result["refusals"])
    assert client.log == []


def test_status_on_the_column_sends_nothing(tmp_path: Path) -> None:
    client = _Client()
    column = AutoScriptColumn("unused", client=client)
    checks, state = preflight(column, _on(tmp_path), StopSignal())
    assert client.log == []
    assert all(c.ok for c in checks), [c for c in checks if not c.ok]
    assert state["objective_m"] == pytest.approx(40e-9) and state["z_m"] == pytest.approx(0.5e-6)


def test_a_frame_goes_out_as_it_did_on_the_column_and_the_beam_is_closed_after(tmp_path: Path) -> None:
    client = _Client()
    column = AutoScriptColumn("unused", client=client)
    frame = column.frame(1024, 2e-6, "HAADF")
    assert frame.shape == (1024, 1024)
    assert client.log == ["acquire ['HAADF'] 1024 2e-06"]
    assert column.is_blanked() is False
    column.blank()
    assert column.is_blanked() is True


def test_z_moves_relatively_and_on_z_alone(monkeypatch) -> None:
    calls: dict[str, Any] = {}

    class StagePosition:
        def __init__(self, **kw: Any) -> None:
            calls.update(kw)
            self.z = kw["z"]

    package = type(sys)("autoscript_tem_microscope_client")
    structures = type(sys)("autoscript_tem_microscope_client.structures")
    structures.StagePosition = StagePosition
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", package)
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client.structures", structures)
    client = _Client()
    AutoScriptColumn("unused", client=client).move_z_by(0.3e-6)
    assert calls == {"z": 0.3e-6}
    assert client.log == ["relative_move z=3e-07"]


def test_the_objective_is_the_stem_objective_channel() -> None:
    client = _Client()
    column = AutoScriptColumn("unused", client=client)
    column.set_objective(-20e-9)
    assert client.optics.focusing.stem.objective.defocus == pytest.approx(-20e-9)
    assert column.objective_m() == pytest.approx(-20e-9)


class _Hangs(_Client):
    def __init__(self) -> None:
        super().__init__()
        self.optics.blanker.blank = lambda: time.sleep(30)


def test_an_autoscript_call_that_never_returns_ends_in_a_named_failure() -> None:
    column = AutoScriptColumn("unused", client=_Hangs(), timeout_s=0.1)
    with pytest.raises(RunFailed, match="AutoScript did not answer blank"):
        column.blank()


def test_autoscripts_chatter_stays_out_of_the_one_json_object(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    class Chatty(_Client):
        def connect(self, host: str, port: int) -> None:
            print(f"Client connecting to [{host}:{port}]")

    module = type(sys)("autoscript_tem_microscope_client")
    module.TemMicroscopeClient = Chatty
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", module)
    local = tmp_path / "local.toml"
    local.write_text(_LOCAL, encoding="utf-8")
    code = main(["status", "--backend", "column", "--json", "--state-dir", str(tmp_path / "s"),
                 "--policy", str(local)])
    captured = capsys.readouterr()
    assert code == 0, captured
    assert _one_json(captured.out)["status"] == "ready"
    assert "Client connecting" in captured.err


def test_a_missing_client_is_a_refusal_not_a_traceback(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", None)
    local = tmp_path / "local.toml"
    local.write_text(_LOCAL, encoding="utf-8")
    code = main(["focus", "--backend", "column", "--json", "--state-dir", str(tmp_path / "s"),
                 "--policy", str(local)])
    out = _one_json(capsys.readouterr().out)
    assert code == 2 and out["status"] == "refused" and "not installed" in out["reason"]


class _SimClient:
    """The AutoScript surface, in front of the simulator: a whole run through the column's door."""

    def __init__(self, sim: SimColumn) -> None:
        outer = self
        self.sim = sim
        self.moves: list[float] = []

        class Blanker:
            @property
            def is_beam_blanked(self) -> bool:
                return sim.blanked

            def blank(self) -> None:
                sim.blank()

        class Objective:
            @property
            def defocus(self) -> float:
                return sim.objective

            @defocus.setter
            def defocus(self, value: float) -> None:
                sim.set_objective(value)

        class Optics:
            blanker = Blanker()
            optical_mode = "Stem"
            focusing = type("F", (), {"stem": type("S", (), {"objective": Objective()})()})()

            @property
            def scan_field_of_view(self) -> float:
                return sim.field

            @scan_field_of_view.setter
            def scan_field_of_view(self, value: float) -> None:
                sim.set_field(value)

        class Stage:
            @property
            def position(self) -> Any:
                return type("P", (), {"x": 0.0, "y": 0.0, "z": sim.z})()

            def relative_move(self, move: Any) -> None:
                outer.moves.append(move.z)
                sim.move_z_by(move.z)

            def get_axis_limits(self, axis: str) -> Any:
                return type("L", (), {"min": -375e-6, "max": 375e-6})()

        class Acquisition:
            def acquire_stem_images(self, names: list[str], size: int, dwell: float) -> list[Any]:
                return [type("I", (), {"data": sim.frame(size, dwell, names[0])})()]

        self.optics = Optics()
        self.specimen = type("S", (), {"stage": Stage()})()
        self.acquisition = Acquisition()
        self.vacuum = type(
            "V", (), {"state": "Ready", "column_valves": type("C", (), {"state": "Opened"})()}
        )()
        detector = type("D", (), {"insertion_state": "Inserted"})()
        self.detectors = type("Ds", (), {"get_scanning_detector": lambda _s, _n: detector})()


def test_a_whole_run_goes_through_the_columns_door(tmp_path: Path, monkeypatch, base_scenario) -> None:
    class StagePosition:
        def __init__(self, z: float) -> None:
            self.z = z

    package = type(sys)("autoscript_tem_microscope_client")
    structures = type(sys)("autoscript_tem_microscope_client.structures")
    structures.StagePosition = StagePosition
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", package)
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client.structures", structures)
    sim = SimColumn(scenario_with(base_scenario, {"z_m": -1.2e-6, "z_focus_m": 0.0}), seed=1)
    client = _SimClient(sim)
    column = AutoScriptColumn("unused", client=client)
    column.wait = lambda _s: None  # the settle is real time on a column
    result = run_focus(column, _on(tmp_path), Paths.under(tmp_path, "column"))
    assert result["status"] == "done", result["reason"]
    assert abs(sim.displayed_offset_m()) < 15e-9
    assert sim.blanked is True and sim.open_after_frame == sim.frames_taken == 11
    assert client.moves and result["stands"]["beam_closed"] is True
    folder = Path(result["record"]).with_suffix("")
    assert len(list(folder.glob("*.npy"))) == 11  # a column's frames are kept


# -- what a microscope PC needs -------------------------------------------------------------------


def test_nothing_posix_only_outside_the_guarded_lock() -> None:
    posix_only = re.compile(r"\b(os\.fork|os\.kill|os\.getuid|signal\.SIGKILL|signal\.alarm|pwd\.|grp\.)")
    for path in _SOURCE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not posix_only.search(text), path
        if "fcntl" in text:
            assert path.name == "session.py" and 'sys.platform == "win32"' in text and "msvcrt" in text


def test_the_files_a_run_makes_have_names_any_file_system_takes(tmp_path: Path, capsys) -> None:
    assert main(["focus", "--backend", "sim", "--json", "--state-dir", str(tmp_path)]) == 0
    record = Path(_one_json(capsys.readouterr().out)["record"])
    made = [p.name for p in (tmp_path / "sim").rglob("*")]
    assert record.name in made
    for name in made:
        assert not re.search(r'[<>:"/\\|?*]', name), name
        assert name == name.rstrip(" .")


def test_a_shipped_profiles_name_fits_a_windows_path(shipped: Profile) -> None:
    for path in (_SOURCE / "profiles").glob("*"):
        assert not re.search(r'[<>:"\\|?* ]', path.name)


def test_a_record_with_windows_line_endings_reads_the_same(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'{"event": "frame", "n": 1}\r\n{"event": "frame", "n": 2}\r\n')
    assert [e["n"] for e in read_events(path)] == [1, 2]


def test_ctrl_c_reaches_the_stop_while_the_run_is_blocked() -> None:
    stop = StopSignal()

    def blocked_like_a_socket() -> str:
        while not stop.engaged():
            time.sleep(0.01)
        return f"stopped by {stop.engaged()}"

    timer = threading.Timer(0.2, _thread.interrupt_main)
    timer.start()
    assert _interruptible(blocked_like_a_socket, stop) == "stopped by Ctrl-C"
    timer.join()


def test_an_error_on_the_run_thread_comes_back_to_the_caller() -> None:
    def fails() -> None:
        raise RunFailed("the named failure")

    with pytest.raises(RunFailed, match="the named failure"):
        _interruptible(fails, StopSignal())


def test_a_console_that_cannot_show_much_still_gets_the_run(tmp_path: Path) -> None:
    """What a cp1252 or cp936 console needs, at its strictest: nothing may need more than ASCII."""
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    run = subprocess.run(
        [sys.executable, "-m", "stemfocus.cli", "focus", "--backend", "sim", "--state-dir",
         str(tmp_path), "--seed", "1"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert run.returncode == 0, run.stderr[-800:]
    assert "near focus" in run.stdout


def test_the_lock_holds_across_processes_and_a_kill_releases_it(tmp_path: Path) -> None:
    lock = tmp_path / "state" / "driver.lock"
    code = (
        "import sys, time\nfrom stemfocus.session import DriverLock\n"
        "with DriverLock(sys.argv[1]):\n    print('held', flush=True)\n    time.sleep(60)\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", code, str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with pytest.raises(DriverBusy), DriverLock(lock, wait_s=0.1):
            pass
    finally:
        holder.kill()
        holder.wait(10)
        if holder.stdout is not None:
            holder.stdout.close()
    deadline = time.monotonic() + 10.0
    while True:
        try:
            with DriverLock(lock, wait_s=0.0):
                break
        except DriverBusy:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)
