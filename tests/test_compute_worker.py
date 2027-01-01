"""The worker's file protocol, exercised as a subprocess: the node side without a node."""

from __future__ import annotations

import errno
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from autoacem.compute.cluster import WORKER_PATH
from autoacem.compute.protocol import (
    CLAIMED_FILE,
    DONE_JSON,
    LEASE_JSON,
    LOG_NAME,
    OUTPUT_DIR,
    STATUS_JSON,
    STOP_FILE,
    TASK_JSON,
    read_json,
)

PY = sys.executable.replace("\\", "/")


def _task(task_dir: Path, script: list[str], *, regex: str | None = None) -> None:
    task_dir.mkdir(parents=True)
    (task_dir / TASK_JSON).write_text(
        json.dumps(
            {
                "task_id": task_dir.name,
                "kind": "test",
                "script": script,
                "progress_regex": regex,
                "collect": [],
                "heartbeat_s": 0.2,
            }
        )
    )


def _run_once(task_dir: Path) -> int:
    return subprocess.run(
        [sys.executable, str(WORKER_PATH), "--once", str(task_dir)], check=False, timeout=60
    ).returncode


def test_the_worker_is_python_39_syntax() -> None:
    """The cluster's system python3 is 3.9.21: no ``match``, no runtime ``X | Y``."""
    import ast

    tree = ast.parse(WORKER_PATH.read_text(encoding="utf-8"), feature_version=(3, 9))
    imports = {
        node.names[0].name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node.names
    }
    assert "autoacem" not in imports and "pydantic" not in imports and "numpy" not in imports


def test_one_task_writes_status_log_and_done(tmp_path: Path) -> None:
    task_dir = tmp_path / "tasks" / "t1"
    script = [
        f'"{PY}" -c "import sys; [print(f\'Iter: {{i}}, Total Loss: {{1/i:.4f}}\') for i in range(1, 4)]"',
        f'"{PY}" -c "open(\'{OUTPUT_DIR}/model_iter0003.hdf5\', \'wb\').write(b\'x\')"',
    ]
    _task(task_dir, script, regex=r"Iter:\s*(?P<iteration>\d+),\s*Total Loss:\s*(?P<loss>[-+0-9.eE]+)")
    assert _run_once(task_dir) == 0
    status = read_json(task_dir / STATUS_JSON)
    done = read_json(task_dir / DONE_JSON)
    assert status is not None and done is not None
    assert status["state"] == "done" and status["progress"] == {"iteration": 3, "loss": pytest.approx(1 / 3, abs=1e-4)}
    assert status["host"] and status["started_at"] and status["worker_python"]
    assert done["state"] == "done" and done["exit_code"] == 0
    assert done["outputs"] == ["output/model_iter0003.hdf5"]
    assert done["duration_s"] >= 0.0 and done["finished_at"] >= done["started_at"]
    log = (task_dir / LOG_NAME).read_text()
    assert "Iter: 1, Total Loss: 1.0000" in log and "Iter: 3" in log


def test_a_failing_command_is_a_failed_task_with_its_exit_code(tmp_path: Path) -> None:
    task_dir = tmp_path / "tasks" / "t2"
    _task(task_dir, [f'"{PY}" -c "import sys; print(\'boom\'); sys.exit(3)"'])
    assert _run_once(task_dir) == 3
    done = read_json(task_dir / DONE_JSON)
    assert done is not None and done["state"] == "failed" and done["exit_code"] == 3
    assert "boom" in (task_dir / LOG_NAME).read_text()
    status = read_json(task_dir / STATUS_JSON)
    assert status is not None and status["state"] == "failed"


def test_a_task_folder_without_a_task_file_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "tasks" / "t3"
    empty.mkdir(parents=True)
    assert _run_once(empty) == 2
    assert not (empty / DONE_JSON).exists()


def test_serve_takes_tasks_as_they_arrive_and_leaves_when_idle(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    (session_dir / "tasks").mkdir(parents=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(WORKER_PATH),
            "--serve",
            str(session_dir),
            "--idle-minutes",
            "0.05",  # three seconds
            "--poll-s",
            "0.2",
        ]
    )
    try:
        deadline = time.time() + 10
        while not (session_dir / LEASE_JSON).exists() and time.time() < deadline:
            time.sleep(0.1)
        lease = read_json(session_dir / LEASE_JSON)
        assert lease is not None and lease["state"] == "active" and lease["tasks_run"] == 0
        # A task appears after the lease is up; the worker claims and runs it.
        _task(session_dir / "tasks" / "late", [f'"{PY}" -c "print(\'served\')"'])
        deadline = time.time() + 10
        while not (session_dir / "tasks" / "late" / DONE_JSON).exists() and time.time() < deadline:
            time.sleep(0.1)
        assert (session_dir / "tasks" / "late" / CLAIMED_FILE).exists()
        assert read_json(session_dir / "tasks" / "late" / DONE_JSON)["state"] == "done"
        # Then nothing arrives, and the worker leaves on its own, saying why.
        proc.wait(timeout=15)
        lease = read_json(session_dir / LEASE_JSON)
        assert lease is not None
        assert lease["state"] == "released" and lease["reason"] == "idle" and lease["tasks_run"] == 1
    finally:
        if proc.poll() is None:
            proc.kill()


def test_serve_stops_when_told(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    (session_dir / "tasks").mkdir(parents=True)
    proc = subprocess.Popen(
        [sys.executable, str(WORKER_PATH), "--serve", str(session_dir), "--idle-minutes", "60", "--poll-s", "0.2"]
    )
    try:
        deadline = time.time() + 10
        while not (session_dir / LEASE_JSON).exists() and time.time() < deadline:
            time.sleep(0.1)
        (session_dir / STOP_FILE).touch()
        proc.wait(timeout=15)
        lease = read_json(session_dir / LEASE_JSON)
        assert lease is not None and lease["state"] == "released" and lease["reason"] == "stop"
    finally:
        if proc.poll() is None:
            proc.kill()


def test_a_task_is_run_once_however_many_workers_reach_it(tmp_path: Path) -> None:
    task_dir = tmp_path / "tasks" / "t4"
    _task(task_dir, [f'"{PY}" -c "print(\'ran\')"'])
    (task_dir / CLAIMED_FILE).write_text("someone else")
    assert _run_once(task_dir) == 0
    assert not (task_dir / DONE_JSON).exists()
    assert "already claimed" in (task_dir / LOG_NAME).read_text()


def test_a_cancel_marker_ends_a_running_task_and_keeps_a_queued_one_unclaimed(tmp_path: Path) -> None:
    from autoacem.compute.protocol import CANCEL_FILE

    # Running: the marker appears mid-task and the command is terminated, the verdict "cancelled".
    running = tmp_path / "running"
    _task(running, [f'"{PY}" -c "import time; time.sleep(30)"'])
    proc = subprocess.Popen([sys.executable, str(WORKER_PATH), "--once", str(running)])
    try:
        deadline = time.time() + 10
        while not (running / STATUS_JSON).exists() and time.time() < deadline:
            time.sleep(0.1)
        t0 = time.time()
        (running / CANCEL_FILE).write_text("cancelled by the operator\n")
        proc.wait(timeout=20)
        assert time.time() - t0 < 15
        done = read_json(running / DONE_JSON)
        assert done is not None and done["state"] == "cancelled" and done["exit_code"] != 0
        assert b"cancelled by the operator" in (running / LOG_NAME).read_bytes()
    finally:
        if proc.poll() is None:
            proc.kill()
    # Queued: a task folder carrying the marker is never claimed by a serving worker.
    session_dir = tmp_path / "session"
    (session_dir / "tasks").mkdir(parents=True)
    _task(session_dir / "tasks" / "withdrawn", [f'"{PY}" -c "print(1)"'])
    (session_dir / "tasks" / "withdrawn" / CANCEL_FILE).write_text("cancelled\n")
    _task(session_dir / "tasks" / "wanted", [f'"{PY}" -c "print(2)"'])
    proc = subprocess.Popen(
        [sys.executable, str(WORKER_PATH), "--serve", str(session_dir), "--idle-minutes", "0.03", "--poll-s", "0.2"]
    )
    try:
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert read_json(session_dir / "tasks" / "wanted" / DONE_JSON)["state"] == "done"
    assert not (session_dir / "tasks" / "withdrawn" / CLAIMED_FILE).exists()
    assert not (session_dir / "tasks" / "withdrawn" / STATUS_JSON).exists()


# --- a filesystem that fills while a lease runs ----------------------------------------------------------


def _worker_module():
    """The worker as a module of its own, the way the node runs the uploaded file."""
    spec = importlib.util.spec_from_file_location("acem_worker_under_test", WORKER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _refuse_writes(worker, monkeypatch, refuse) -> list[str]:
    """``write_json`` raises ENOSPC whenever ``refuse(path, nth_call)`` says so; returns the paths asked for."""
    real = worker.write_json
    asked: list[str] = []

    def write(path, payload):
        asked.append(path)
        if refuse(path, len(asked)):
            raise OSError(errno.ENOSPC, "No space left on device", path)
        real(path, payload)

    monkeypatch.setattr(worker, "write_json", write)
    return asked


class _FullLog:
    def write(self, raw: bytes) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    def flush(self) -> None:
        return None


def test_a_heartbeat_the_filesystem_refuses_is_skipped(tmp_path: Path, monkeypatch) -> None:
    worker = _worker_module()
    _refuse_writes(worker, monkeypatch, lambda path, n: True)
    assert worker.beat_json(str(tmp_path / STATUS_JSON), {"state": "running"}) is False
    assert not (tmp_path / STATUS_JSON).exists()


def test_a_verdict_is_tried_again_until_it_lands(tmp_path: Path, monkeypatch) -> None:
    worker = _worker_module()
    asked = _refuse_writes(worker, monkeypatch, lambda path, n: n <= 2)
    path = tmp_path / DONE_JSON
    assert worker.keep_json(str(path), {"state": "done"}, tries=5, wait_s=0.0) is True
    assert len(asked) == 3
    assert read_json(path) == {"state": "done"}


def test_a_verdict_gives_up_after_its_tries(tmp_path: Path, monkeypatch) -> None:
    worker = _worker_module()
    asked = _refuse_writes(worker, monkeypatch, lambda path, n: True)
    assert worker.keep_json(str(tmp_path / DONE_JSON), {"state": "done"}, tries=4, wait_s=0.0) is False
    assert len(asked) == 4


def test_a_task_outlives_a_filesystem_that_refuses_every_heartbeat(tmp_path: Path, monkeypatch) -> None:
    """Every status write raises. The task runs to its end all the same, and its verdict, refused once,
    lands at the second try."""
    worker = _worker_module()
    task_dir = tmp_path / "filled"
    _task(task_dir, [f'"{PY}" -c "import time; print(1); time.sleep(1.0); print(2)"'])
    verdicts = []

    def refuse(path, n):
        if path.endswith(DONE_JSON):
            verdicts.append(n)
            return len(verdicts) == 1
        return True

    asked = _refuse_writes(worker, monkeypatch, refuse)
    patient = worker.keep_json
    monkeypatch.setattr(
        worker, "keep_json", lambda path, payload, tries=60, wait_s=10.0: patient(path, payload, tries, 0.0)
    )
    assert worker.run_task(str(task_dir)) == 0
    done = read_json(task_dir / DONE_JSON)
    assert done is not None and done["state"] == "done" and done["exit_code"] == 0
    assert len(verdicts) == 2
    assert sum(1 for path in asked if path.endswith(STATUS_JSON)) >= 3  # start, heartbeats, end: all refused
    assert not (task_dir / STATUS_JSON).exists()
    assert b"2" in (task_dir / LOG_NAME).read_bytes()


def test_a_log_that_cannot_be_written_loses_lines_and_not_the_task(tmp_path: Path) -> None:
    worker = _worker_module()
    assert worker.log_line(_FullLog(), b"lost\n") is False
    task_dir = tmp_path / "mute"
    (task_dir / OUTPUT_DIR).mkdir(parents=True)
    status = {"state": "running", "gpu": None, "host": "here", "progress": {}}
    code = worker._run_with_log(
        str(task_dir), _FullLog(), status, str(task_dir / STATUS_JSON), worker.now_iso(), time.time(), 0.2,
        None, dict(os.environ), {"args": f'"{PY}" -c "print(1); print(2)"', "shell": True},
    )
    assert code == 0
    done = read_json(task_dir / DONE_JSON)
    assert done is not None and done["state"] == "done"
    assert read_json(task_dir / STATUS_JSON)["state"] == "done"


def test_a_shell_that_cannot_start_still_leaves_a_verdict_on_a_full_log(tmp_path: Path) -> None:
    worker = _worker_module()
    task_dir = tmp_path / "noshell"
    task_dir.mkdir()
    status = {"state": "running", "gpu": None, "host": "here", "progress": {}}
    code = worker._run_with_log(
        str(task_dir), _FullLog(), status, str(task_dir / STATUS_JSON), worker.now_iso(), time.time(), 0.2,
        None, dict(os.environ), {"args": [str(tmp_path / "no-such-program")]},
    )
    assert code == 127
    done = read_json(task_dir / DONE_JSON)
    assert done is not None and done["state"] == "failed" and done["exit_code"] == 127
