"""What a microscope's PC needs: it runs Windows. These run on every platform."""

from __future__ import annotations

import _thread
import ast
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import zonewalk
from zonewalk.cli import _interruptible, main
from zonewalk.driver import StopSignal
from zonewalk.errors import Refused
from zonewalk.session import Busy, Paths, WriterLock
from zw_helpers import drive

_SOURCE = Path(zonewalk.__file__).parent
_HOLD = """
import sys, time
from zonewalk.session import WriterLock
with WriterLock(sys.argv[1]):
    print("held", flush=True)
    time.sleep(60)
"""


def test_a_run_holds_the_column_across_processes_and_a_kill_releases_it(tmp_path: Path) -> None:
    lock = tmp_path / "state" / "writer.lock"
    holder = subprocess.Popen([sys.executable, "-c", _HOLD, str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with pytest.raises(Busy), WriterLock(lock, wait_s=0.1):
            pass
    finally:
        holder.kill()
        holder.wait(10)
        if holder.stdout is not None:
            holder.stdout.close()
    deadline = time.monotonic() + 10.0
    while True:
        try:
            with WriterLock(lock, wait_s=0.0):
                break
        except Busy:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)


def test_a_second_run_is_refused_while_one_holds_the_column(sim, profile, paths) -> None:
    with WriterLock(paths.lock), pytest.raises(Refused, match="another run"):
        drive("look", sim, profile, paths)
    assert sim.open_seconds() == 0.0


def test_ctrl_c_reaches_the_stop_while_the_job_is_blocked() -> None:
    stop = StopSignal()
    release = threading.Event()

    def job() -> str:
        release.wait(20.0)
        return "ended"

    def press() -> None:
        time.sleep(0.3)
        _thread.interrupt_main()

    threading.Thread(target=press, daemon=True).start()
    threading.Thread(target=lambda: (stop_wait(stop), release.set()), daemon=True).start()
    assert _interruptible(job, stop) == "ended"
    assert stop.engaged() == "Ctrl-C"


def stop_wait(stop: StopSignal) -> None:
    deadline = time.monotonic() + 15.0
    while stop.engaged() is None and time.monotonic() < deadline:
        time.sleep(0.02)


def test_run_files_are_named_as_any_file_system_takes(sim, profile, paths) -> None:
    result = drive("look", sim, profile, paths)
    record = Path(result["record"])
    assert record.exists()
    for part in record.relative_to(paths.root).parts:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+", part), part
    assert result["left"]


def test_a_second_run_in_a_second_never_overwrites_a_record(sim, profile, paths) -> None:
    records = {drive("look", sim, profile, paths)["record"] for _ in range(3)}
    assert len(records) == 3


def test_a_state_folder_with_spaces_and_accents_works(tmp_path: Path, capsys) -> None:
    folder = tmp_path / "Données de la colonne" / "x y"
    code = main(
        ["look", "--backend", "sim", "--json", "--state-dir", str(folder), "--current-pa", "74",
         "--budget", "1e9", "--seed", "3"]
    )
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and Path(out["record"]).exists()


def test_the_fixtures_are_named_as_any_file_system_takes() -> None:
    for path in (Path(__file__).parent / "data").iterdir():
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+", path.name), path


def test_no_posix_only_call_outside_its_guard() -> None:
    posix_only = {"fork", "kill", "getuid", "setsid", "killpg", "SIGKILL", "SIGTERM", "SIGALRM", "alarm"}
    for path in _SOURCE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute):
                assert node.attr not in posix_only, (path, node.attr)
    guarded = (_SOURCE / "session.py").read_text(encoding="utf-8")
    assert guarded.index('if sys.platform == "win32":') < guarded.index("import fcntl")


def test_the_record_can_be_read_with_a_utf8_reader_whatever_the_console(sim, profile, paths) -> None:
    result = drive("look", sim, profile, paths)
    lines = Path(result["record"]).read_bytes().decode("utf-8").splitlines()
    assert json.loads(lines[-1])["event"] == "end"


def test_the_path_type_is_not_assumed() -> None:
    assert Paths.under("relative/folder", "sim").root.name == "sim"
    assert Paths.under(None, "column").root.parts[-2:] == (".zonewalk", "column")
