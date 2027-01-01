"""The contract of an agent tool: one JSON object, no prompts, no default backend, refusals before dose, the
shipped policy off, standalone, and what a Windows PC needs."""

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
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import stemnav
from stemnav.cli import _interruptible, main
from stemnav.driver import StopSignal
from stemnav.png import read_png, to_grey
from stemnav.profile import Profile, ProfileError
from stemnav.record import read_events
from stemnav.session import Busy, DriverLock

_SOURCE = Path(stemnav.__file__).parent
_STDLIB = set(sys.stdlib_module_names)
_CONFIRMED = '["stage_move_cap", "stage_approach_legs", "stage_first_run_watched"]'


def _one_json(text: str) -> dict[str, Any]:
    """Exactly one JSON object, and nothing else around it."""
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 1, text
    out = json.loads(lines[0], parse_constant=lambda bad: pytest.fail(f"{bad} in the output"))
    assert isinstance(out, dict)
    return out


def _sim(tmp_path: Path, *args: str) -> list[str]:
    return [*args, "--backend", "sim", "--json", "--state-dir", str(tmp_path)]


def _cli(capsys, argv: list[str]) -> tuple[int, dict[str, Any]]:
    code = main(argv)
    return code, _one_json(capsys.readouterr().out)


def _scenario(tmp_path: Path) -> Path:
    """Small frames, so the command line is quick: a profile of the shipped numbers at 192 px."""
    data = tomllib.loads((_SOURCE / "profiles" / "acem_spectra_ultra_300kv.toml").read_text(encoding="utf-8"))
    data["frame"]["px"] = 192
    lines = []
    for section, table in data.items():
        lines.append(f"[{section}]")
        for key, value in table.items():
            lines.append(f"{key} = {json.dumps(value)}")
    path = tmp_path / "small.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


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
    allowed = _STDLIB | {"numpy", "stemnav", "autoscript_tem_microscope_client"}
    for path in _SOURCE.rglob("*.py"):
        assert _imports(path) <= allowed, (path, _imports(path) - allowed)


def test_it_imports_nothing_from_its_neighbours_and_runs_with_none_of_them(tmp_path: Path) -> None:
    profile = _scenario(tmp_path)
    code = (
        "import sys\n"
        "from stemnav.cli import main\n"
        f"status = main(['frame', '--backend', 'sim', '--json', '--fov-nm', '5560', '--profile', {str(profile)!r},"
        f" '--state-dir', {str(tmp_path / 's')!r}])\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('PySide6', 'autoacem', 'autoacem_optics', 'probetune', 'stemfocus', 'zonewalk', 'scipy')]\n"
        "assert status == 0 and not bad, (status, bad)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-800:]


def test_no_window_and_no_prompt_anywhere_in_the_source() -> None:
    for path in _SOURCE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "input(" not in text, path
        assert "PySide" not in text and "tkinter" not in text and "matplotlib" not in text, path


# -- the command line -----------------------------------------------------------------------------


def test_every_command_needs_a_backend_and_none_defaults_to_a_column(tmp_path: Path, capsys) -> None:
    for command in (["status"], ["frame", "--fov-nm", "5560"], ["report"]):
        code, out = _cli(capsys, [*command, "--json", "--state-dir", str(tmp_path)])
        assert code == 2 and out["status"] == "refused" and "--backend" in out["reason"]


def test_a_goto_takes_a_pixel_or_an_offset_and_not_both(tmp_path: Path, capsys) -> None:
    base = _sim(tmp_path, "goto", "--ref", "x.npy")
    for extra in ([], ["--px", "1", "2", "--nm", "3", "4"]):
        code, out = _cli(capsys, [*base, *extra])
        assert code == 2 and out["status"] == "refused" and out["reason"].startswith("usage")


def test_status_reads_only_and_says_what_is_true(tmp_path: Path, capsys) -> None:
    code, out = _cli(capsys, _sim(tmp_path, "status"))
    assert code == 0 and out["status"] == "ready"
    names = {c["name"] for c in out["checks"]}
    assert {"STEM", "column valves", "blanker", "scan rotation", "stage map", "tilt"} <= names
    assert out["blanked"] is True and out["scan_rotation_deg"] == 0.0
    assert out["map"]["from"] == "the profile" and out["map"]["now"]["rotated_by_deg"] == pytest.approx(20.0)
    assert out["stop_file"].endswith("STOP")
    assert not list((tmp_path / "sim").glob("runs/*/*.jsonl"))


def test_frame_writes_a_reference_that_says_everything_needed_to_reuse_it(tmp_path: Path, capsys) -> None:
    profile = _scenario(tmp_path)
    code, out = _cli(capsys, [*_sim(tmp_path, "frame", "--fov-nm", "5560"), "--profile", str(profile)])
    assert code == 0 and out["status"] == "done"
    npy, sidecar, png = Path(out["reference"]), Path(out["json"]), Path(out["png"])
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    for key in ("field_nm", "scan_rotation_rad", "stage_um", "tilt_deg", "px", "nm_per_px", "convention",
                "centre_px", "taken_at", "backend"):
        assert meta.get(key) is not None, key
    assert meta["convention"] == "autoacem" and meta["px"] == [192, 192]
    assert meta["centre_px"] == [95.5, 95.5]
    frame = np.load(npy)
    assert (read_png(png) == to_grey(frame)).all()  # look at the PNG, pick a pixel: it is the frame's
    assert out["stands"]["beam_closed"] is True


def test_frame_then_goto_in_separate_processes_arrives(tmp_path: Path, capsys) -> None:
    """As an agent runs it: the simulator keeps its stage between commands."""
    profile = _scenario(tmp_path)
    common = ["--profile", str(profile)]
    code, made = _cli(capsys, [*_sim(tmp_path, "frame", "--fov-nm", "5560"), *common])
    assert code == 0
    code, out = _cli(capsys, [*_sim(tmp_path, "goto", "--ref", made["png"], "--px", "40", "150"), *common])
    assert code == 0 and out["status"] == "done", out["reason"]
    assert out["residual_norm_nm"] <= 30.0 and out["arrived"] is True
    assert out["target_px"] == [40.0, 150.0]
    for key in ("rounds", "residual_nm", "total_move_um", "moves", "map", "record", "stands"):
        assert key in out, key
    code, report = _cli(capsys, _sim(tmp_path, "report"))
    assert code == 0 and report["record"] == out["record"] and report["command"] == "goto"
    assert main(["report", out["record"], "--backend", "sim"]) == 0
    text = capsys.readouterr().out
    assert "move 1" in text and "what stands" in text


def test_calibrate_through_the_command_line_keeps_the_map(tmp_path: Path, capsys) -> None:
    profile = _scenario(tmp_path)
    code, out = _cli(capsys, [*_sim(tmp_path, "calibrate", "--fov-nm", "5560"), "--profile", str(profile)])
    assert code == 0 and out["status"] == "done", out["reason"]
    assert Path(out["map_stored"]).exists()
    code, status = _cli(capsys, _sim(tmp_path, "status"))
    assert status["map"]["from"] == "a calibration on this backend"
    code, fresh = _cli(capsys, [*_sim(tmp_path, "status"), "--fresh"])
    assert fresh["map"]["from"] == "the profile"


def test_a_scenario_file_sets_the_simulator_and_a_typo_in_it_is_refused(tmp_path: Path, capsys) -> None:
    profile = _scenario(tmp_path)
    flat = tmp_path / "flat.toml"
    flat.write_text("[scenario]\nfeatureless = true\n", encoding="utf-8")
    code, out = _cli(capsys, [*_sim(tmp_path / "a", "frame", "--fov-nm", "5560"), "--profile", str(profile),
                              "--scenario", str(flat)])
    assert code == 0 and out["usable"] is False and "no structure" in out["reason"]
    flat.write_text("[scenario]\nfeaturles = true\n", encoding="utf-8")
    code, out = _cli(capsys, [*_sim(tmp_path / "b", "status"), "--scenario", str(flat)])
    assert code == 2 and "featurles" in out["reason"]


def test_report_with_no_record_and_on_a_record_with_no_end(tmp_path: Path, capsys) -> None:
    code, out = _cli(capsys, _sim(tmp_path, "report"))
    assert code == 2 and "no run" in out["reason"]
    path = tmp_path / "cut.jsonl"
    path.write_text('{"event": "start", "run": "x"}\n{"event": "frame"', encoding="utf-8")
    code, out = _cli(capsys, ["report", str(path), "--backend", "sim", "--json"])
    assert code == 0 and out["status"] == "unfinished"


def test_a_stop_file_refuses_through_the_command_line(tmp_path: Path, capsys) -> None:
    flag = tmp_path / "sim" / "STOP"
    flag.parent.mkdir(parents=True)
    flag.write_text("", encoding="utf-8")
    code, out = _cli(capsys, _sim(tmp_path, "frame", "--fov-nm", "5560"))
    assert code == 2 and out["status"] == "refused" and "stop file" in out["reason"]


def test_the_simulator_takes_no_policy_and_a_column_no_scenario(tmp_path: Path, capsys) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nframes = "on"\n', encoding="utf-8")
    code, out = _cli(capsys, [*_sim(tmp_path, "status"), "--policy", str(local)])
    assert code == 2 and "no --policy" in out["reason"]
    for extra in (["--seed", "1"], ["--fresh"]):
        code, out = _cli(capsys, ["status", "--backend", "column", "--json", "--state-dir", str(tmp_path),
                                  *extra])
        assert code == 2 and "simulator" in out["reason"]


def _no_client(monkeypatch) -> list[str]:
    """Any attempt to reach AutoScript is recorded, and fails."""
    tried: list[str] = []

    class Client:
        def __init__(self) -> None:
            tried.append("client")

        def connect(self, host: str, port: int) -> None:
            tried.append(f"connect {host}")
            raise ConnectionError("no column here")

    module = type(sys)("autoscript_tem_microscope_client")
    module.TemMicroscopeClient = Client
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", module)
    return tried


def test_the_shipped_policy_refuses_a_column_and_connects_to_nothing(tmp_path: Path, capsys, monkeypatch) -> None:
    tried = _no_client(monkeypatch)
    ref = tmp_path / "r.npy"
    for command in (["frame", "--fov-nm", "5560"], ["calibrate", "--fov-nm", "5560"],
                    ["goto", "--ref", str(ref), "--px", "1", "1"]):
        code, out = _cli(capsys, [*command, "--backend", "column", "--json", "--state-dir", str(tmp_path)])
        assert code == 2 and out["status"] == "refused"
        assert "policy.frames: off" in out["reason"] and "host" in out["reason"]
    assert tried == []


def test_status_on_a_column_with_the_shipped_policy_says_why_not(tmp_path: Path, capsys, monkeypatch) -> None:
    tried = _no_client(monkeypatch)
    code, out = _cli(capsys, ["status", "--backend", "column", "--json", "--state-dir", str(tmp_path)])
    assert code == 2 and out["status"] == "not ready"
    failed = {c["name"] for c in out["checks"] if not c["ok"]}
    assert {"policy.frames", "policy.moves", "open limits", "column"} <= failed
    assert "stage_first_run_watched" in out["open_limits"]
    assert tried == []


def test_an_open_limit_not_confirmed_refuses_a_move_but_not_a_frame(tmp_path: Path, capsys, monkeypatch) -> None:
    tried = _no_client(monkeypatch)
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nframes = "on"\nmoves = "on"\nhost = "somewhere"\n'
                     'confirmed = ["stage_move_cap"]\n', encoding="utf-8")
    base = ["--backend", "column", "--json", "--state-dir", str(tmp_path), "--policy", str(local)]
    code, out = _cli(capsys, ["calibrate", "--fov-nm", "5560", *base])
    assert code == 2 and "stage_first_run_watched" in out["reason"] and "stage_move_cap" not in out["reason"]
    assert tried == []
    code, out = _cli(capsys, ["frame", "--fov-nm", "5560", *base])  # a frame moves nothing: it may connect
    assert code == 2 and "no connection to somewhere" in out["reason"]
    assert tried == ["client", "connect somewhere"]


def test_a_missing_client_is_a_refusal_not_a_traceback(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", None)
    local = tmp_path / "local.toml"
    local.write_text(f'[policy]\nframes = "on"\nmoves = "on"\nhost = "somewhere"\nconfirmed = {_CONFIRMED}\n',
                     encoding="utf-8")
    code, out = _cli(capsys, ["frame", "--fov-nm", "5560", "--backend", "column", "--json", "--state-dir",
                              str(tmp_path), "--policy", str(local)])
    assert code == 2 and out["status"] == "refused" and "not installed" in out["reason"]


def test_autoscripts_chatter_stays_out_of_the_one_json_object(tmp_path: Path, capsys, monkeypatch) -> None:
    class Chatty:
        def connect(self, host: str, port: int) -> None:
            print(f"Client connecting to [{host}:{port}]")
            raise ConnectionError("and then nothing")

    module = type(sys)("autoscript_tem_microscope_client")
    module.TemMicroscopeClient = Chatty
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", module)
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nframes = "on"\nhost = "somewhere"\n', encoding="utf-8")
    code = main(["status", "--backend", "column", "--json", "--state-dir", str(tmp_path / "s"),
                 "--policy", str(local)])
    captured = capsys.readouterr()
    assert code == 2 and _one_json(captured.out)["status"] == "refused"
    assert "Client connecting" in captured.err


def test_the_simulators_files_never_mix_with_a_columns(tmp_path: Path, capsys) -> None:
    profile = _scenario(tmp_path)
    assert main([*_sim(tmp_path, "frame", "--fov-nm", "5560"), "--profile", str(profile)]) == 0
    capsys.readouterr()
    code, out = _cli(capsys, ["report", "--backend", "column", "--json", "--state-dir", str(tmp_path)])
    assert code == 2 and "no run" in out["reason"]


# -- profiles -------------------------------------------------------------------------------------


def test_the_shipped_profile_holds_what_was_measured_and_no_address(shipped: Profile) -> None:
    assert shipped.policy.frames == "off" and shipped.policy.moves == "off"
    assert shipped.policy.host == "" and shipped.dose.current_pa is None
    assert shipped.limits.alpha_deg == 35.0  # the holder's rating, enforced
    assert set(shipped.open) == {"stage_move_cap", "stage_approach_legs", "stage_first_run_watched"}
    assert shipped.goto.tol_nm == 30.0 and shipped.goto.rounds == 6 and shipped.goto.max_move_um == 5.0
    for path in (_SOURCE / "profiles").glob("*.toml"):
        assert not re.search(r"\d+\.\d+\.\d+\.\d+", path.read_text(encoding="utf-8")), path


def test_a_local_policy_turns_it_on_and_only_the_policy(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nmoves = "on"\nhost = "somewhere"\n[dose]\ncurrent_pa = 74.0\n',
                     encoding="utf-8")
    p = Profile.load("acem_spectra_ultra_300kv", policy=local)
    assert p.policy.moves == "on" and p.policy.frames == "off" and p.dose.current_pa == 74.0
    assert "host" not in p.to_dict()["policy"]  # a record never carries the address
    local.write_text("[goto]\ntol_nm = 1.0\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="holds .policy. and .dose."):
        Profile.load("acem_spectra_ultra_300kv", policy=local)
    local.write_text('[policy]\nconfirmed = ["nothing_open"]\n', encoding="utf-8")
    with pytest.raises(ProfileError, match="not open"):
        Profile.load("acem_spectra_ultra_300kv", policy=local)


@pytest.mark.parametrize(
    ("section", "change", "match"),
    [
        ("typo", {}, "unknown profile section"),
        ("goto", {"tol": 30.0}, "unknown .goto. key"),
        ("policy", {"moves": "yes"}, "policy.moves is on or off"),
        ("goto", {"tol_nm": -1.0}, "positive"),
        ("map", {"convention": "autoscript-raw"}, "only one this package reads"),
        ("map", {"rotation_sense": 2}, "1 or -1"),
    ],
)
def test_a_profile_that_cannot_be_used_says_why(section: str, change: dict, match: str) -> None:
    data = tomllib.loads((_SOURCE / "profiles" / "acem_spectra_ultra_300kv.toml").read_text(encoding="utf-8"))
    data[section] = {**data.get(section, {}), **change}
    with pytest.raises(ProfileError, match=match):
        Profile.from_dict(data)


def test_a_missing_number_is_refused_not_defaulted() -> None:
    data = tomllib.loads((_SOURCE / "profiles" / "acem_spectra_ultra_300kv.toml").read_text(encoding="utf-8"))
    del data["goto"]["max_move_um"]
    with pytest.raises(ProfileError, match="needs max_move_um"):
        Profile.from_dict(data)


# -- what a Windows PC needs ----------------------------------------------------------------------


def test_nothing_posix_only_outside_the_guarded_lock() -> None:
    posix_only = re.compile(r"\b(os\.fork|os\.kill|os\.getuid|signal\.SIGKILL|signal\.alarm|pwd\.|grp\.)")
    for path in _SOURCE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not posix_only.search(text), path
        if "fcntl" in text:
            assert path.name == "session.py" and 'sys.platform == "win32"' in text and "msvcrt" in text


def test_the_files_a_run_makes_have_names_any_file_system_takes(tmp_path: Path, capsys) -> None:
    profile = _scenario(tmp_path)
    assert main([*_sim(tmp_path, "frame", "--fov-nm", "5560"), "--profile", str(profile)]) == 0
    capsys.readouterr()
    made = [p.name for p in (tmp_path / "sim").rglob("*")]
    assert any(name.endswith(".png") for name in made)
    for name in made:
        assert not re.search(r'[<>:"/\\|?*]', name), name
        assert name == name.rstrip(" .")


def test_a_record_is_strict_json_line_by_line(tmp_path: Path, capsys) -> None:
    profile = _scenario(tmp_path)
    assert main([*_sim(tmp_path, "frame", "--fov-nm", "5560"), "--profile", str(profile)]) == 0
    record = Path(_one_json(capsys.readouterr().out)["record"])
    for line in record.read_text(encoding="utf-8").splitlines():
        json.loads(line, parse_constant=lambda bad: pytest.fail(f"{bad} in a record"))
    assert read_events(record)[0]["event"] == "start"


def test_a_console_that_cannot_show_much_still_gets_the_run(tmp_path: Path) -> None:
    """What a cp1252 or cp936 console needs, at its strictest: nothing may need more than ASCII."""
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    run = subprocess.run(
        [sys.executable, "-m", "stemnav.cli", "frame", "--backend", "sim", "--fov-nm", "5560", "--profile",
         str(_scenario(tmp_path)), "--state-dir", str(tmp_path / "s")],
        capture_output=True, text=True, env=env, check=False,
    )
    assert run.returncode == 0, run.stderr[-800:]
    assert "reference" in run.stdout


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


def test_the_lock_holds_across_processes_and_a_kill_releases_it(tmp_path: Path) -> None:
    lock = tmp_path / "state" / "driver.lock"
    code = (
        "import sys, time\nfrom stemnav.session import DriverLock\n"
        "with DriverLock(sys.argv[1]):\n    print('held', flush=True)\n    time.sleep(60)\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", code, str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with pytest.raises(Busy), DriverLock(lock, wait_s=0.1):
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
        except Busy:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)
