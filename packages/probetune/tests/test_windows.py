"""What a microscope PC needs: it runs Windows.

These run on every platform, and CI runs them on Windows, where they matter.
"""

from __future__ import annotations

import _thread
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from probetune import files
from probetune.backends.column import AutoScriptColumn
from probetune.cli import _interruptible, main
from probetune.driver import StopSignal
from probetune.errors import RunFailed
from probetune.record import RunModel, Tail, read_events
from probetune.session import WriterBusy, WriterLock

_HOLD = """
import sys, time
from probetune.session import WriterLock
with WriterLock(sys.argv[1]):
    print("held", flush=True)
    time.sleep(60)
"""


def test_the_writers_lock_holds_across_processes_and_a_kill_releases_it(tmp_path: Path) -> None:
    lock = tmp_path / "state" / "writer.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(lock)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with pytest.raises(WriterBusy), WriterLock(lock, wait_s=0.1):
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
        except WriterBusy:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)


def test_a_lock_can_be_taken_again_after_it_is_let_go(tmp_path: Path) -> None:
    lock = tmp_path / "writer.lock"
    for _ in range(3):
        with WriterLock(lock), pytest.raises(WriterBusy), WriterLock(lock, wait_s=0.0):
            pass


def test_a_brief_hold_on_the_lock_is_waited_out(tmp_path: Path) -> None:
    lock = tmp_path / "writer.lock"
    held = threading.Event()

    def brief() -> None:
        with WriterLock(lock):
            held.set()
            time.sleep(0.15)

    thread = threading.Thread(target=brief)
    thread.start()
    held.wait(5)
    with WriterLock(lock, wait_s=3.0):
        pass
    thread.join()


def test_a_replace_waits_out_a_brief_hold(tmp_path: Path, monkeypatch) -> None:
    target, source = tmp_path / "ledger.jsonl", tmp_path / "ledger.tmp"
    target.write_text("old\n", encoding="utf-8")
    source.write_text("new\n", encoding="utf-8")
    real, calls = Path.replace, {"n": 0}

    def held_twice(self: Path, to: Path) -> Path:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "the process cannot access the file")
        return real(self, to)

    monkeypatch.setattr(Path, "replace", held_twice)
    monkeypatch.setattr(files, "_WAIT_S", 0.001)
    files.replace_file(source, target)
    assert calls["n"] == 3 and files.read_text(target) == "new\n"


def test_a_replace_that_never_clears_says_so(tmp_path: Path, monkeypatch) -> None:
    def always(self: Path, to: Path) -> Path:
        raise PermissionError(13, "the process cannot access the file")

    monkeypatch.setattr(Path, "replace", always)
    monkeypatch.setattr(files, "_WAIT_S", 0.0)
    with pytest.raises(PermissionError):
        files.replace_file(tmp_path / "a", tmp_path / "b")


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses this")
def test_a_real_open_handle_on_windows_is_waited_out(tmp_path: Path) -> None:
    target, source = tmp_path / "ledger.jsonl", tmp_path / "ledger.tmp"
    target.write_text("old\n", encoding="utf-8")
    source.write_text("new\n", encoding="utf-8")
    opened = threading.Event()

    def reader() -> None:
        with target.open(encoding="utf-8"):
            opened.set()
            time.sleep(0.4)

    thread = threading.Thread(target=reader)
    thread.start()
    opened.wait(5)
    files.replace_file(source, target)
    thread.join()
    assert target.read_text(encoding="utf-8") == "new\n"


def test_a_record_with_windows_line_endings_reads_the_same(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'{"event": "note", "text": "a"}\r\n{"event": "note", "text": "b"}\r\n')
    assert [e["text"] for e in read_events(path)] == ["a", "b"]
    tail = Tail(path)
    assert [e["text"] for e in tail.poll()] == ["a", "b"]
    with path.open("ab") as fh:
        fh.write(b'{"event": "note", "text": "c"}\r\n')
    assert [e["text"] for e in tail.poll()] == ["c"]
    model = RunModel.from_file(path)
    assert model.notes == ["a", "b", "c"]


def test_a_console_that_cannot_show_much_still_gets_the_run(tmp_path: Path) -> None:
    """What a cp1252 or cp936 console needs, at its strictest: nothing may need more than ASCII."""
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    state = tmp_path / "state"
    run = subprocess.run(
        [sys.executable, "-m", "probetune.cli", "tune", "--backend", "sim", "--fresh", "--gui-idle", "--state-dir",
         str(state), "--seed", "6"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert run.returncode == 0, run.stderr[-800:]
    record = next(line for line in run.stdout.splitlines() if line.startswith("record: "))[8:]
    report = subprocess.run(
        [sys.executable, "-m", "probetune.cli", "report", record, "--landing"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert report.returncode == 0, report.stderr[-800:]
    assert "D50 pm" in report.stdout


def test_the_report_expands_its_own_wildcards(tmp_path: Path, capsys) -> None:
    assert main(["tune", "--backend", "sim", "--fresh", "--gui-idle", "--state-dir", str(tmp_path),
                 "--seed", "6", "--json"]) == 0
    capsys.readouterr()
    pattern = str(tmp_path / "sim" / "runs" / "*" / "quick_*.jsonl")
    assert main(["report", pattern]) == 0
    assert "D50 pm" in capsys.readouterr().out


def test_a_wildcard_that_matches_nothing_is_said(tmp_path: Path, capsys) -> None:
    assert main(["report", str(tmp_path / "*.jsonl")]) == 2
    assert "no record matches" in capsys.readouterr().err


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


class _Blanker:
    is_beam_blanked = True

    def blank(self) -> None:
        pass

    def unblank(self) -> None:
        time.sleep(30)


class _Optics:
    blanker = _Blanker()
    scan_field_of_view = 2.47e-7


class _Client:
    optics = _Optics()


def test_an_autoscript_call_that_never_returns_ends_in_a_named_failure() -> None:
    column = AutoScriptColumn("unused", client=_Client(), timeout_s=0.1)
    with pytest.raises(RunFailed, match="AutoScript did not answer unblank"):
        column.unblank()


def test_autoscripts_chatter_on_connecting_stays_out_of_stdout(
    monkeypatch, capsys
) -> None:
    class Chatty(_Client):
        def connect(self, host: str, port: int) -> None:
            print(f"Client connecting to [{host}:{port}]")

    module = type(sys)("autoscript_tem_microscope_client")
    module.TemMicroscopeClient = Chatty
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", module)
    AutoScriptColumn("somewhere", 7521)
    captured = capsys.readouterr()
    assert captured.out == "" and "Client connecting" in captured.err


def test_the_result_on_stdout_is_one_json_object(tmp_path: Path, capsys) -> None:
    assert main(["check", "--backend", "sim", "-n", "1", "--json", "--state-dir", str(tmp_path),
                 "--seed", "1"]) == 0
    json.loads(capsys.readouterr().out)
