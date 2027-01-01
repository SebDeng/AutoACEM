"""The local cluster: the worker as a subprocess under a directory on this machine.

The twin's counterpart for the compute plane. It runs the real ``worker.py``
with this interpreter, keeps "remote" folders under one root, and answers
``job_state`` from the process table, so every state the manager handles —
queued, running, done, failed, lost — can be produced on a laptop with no
network. Tests use it; so does a developer without a cluster account.

Like a real cluster's, its jobs outlive the process that submitted them: a
worker is started in its own session and ``close`` forgets it rather than
killing it, so ``autoacem compute submit`` can exit and ``compute status``
in a later process finds the job by its pid (``job.pid`` in the task
folder) and reads its state from the process table.
"""

from __future__ import annotations

import fnmatch
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from .cluster import WORKER_PATH
from .protocol import LEASE_JSON, STOP_FILE

#: Where a task's (or a lease's) worker pid is written, for a later process to find it.
JOB_PID = "job.pid"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        still_active = 259
        alive = bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)))
        ctypes.windll.kernel32.CloseHandle(handle)
        return alive and exit_code.value == still_active
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class LocalCluster:
    def __init__(self, root: Path | None = None, *, python: str | None = None) -> None:
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        if root is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="autoacem-compute-")
            root = Path(self._tmp.name)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._python = python or sys.executable
        self._jobs: dict[str, subprocess.Popen[bytes]] = {}
        self._lock = threading.Lock()

    # -- lifetime ---------------------------------------------------------------

    def connect(self) -> None:
        return None

    def close(self) -> None:
        """Forget the jobs (they run on); drop a temporary root."""
        with self._lock:
            self._jobs.clear()
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    # -- files ------------------------------------------------------------------

    def _path(self, remote: str) -> Path:
        return Path(remote)

    def put_tree(self, local: Path, remote: str) -> int:
        target = self._path(remote)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(local, target)
        return sum(p.stat().st_size for p in target.rglob("*") if p.is_file())

    def get_files(self, remote: str, patterns: Sequence[str], local: Path) -> list[str]:
        source = self._path(remote)
        if not source.is_dir():
            return []
        brought: list[str] = []
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(source).as_posix()
            if not any(fnmatch.fnmatch(rel, pattern) for pattern in patterns):
                continue
            dest = Path(local) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            brought.append(rel)
        return brought

    def read_text(self, remote: str) -> str | None:
        try:
            return self._path(remote).read_text(encoding="utf-8")
        except OSError:
            return None

    def read_from(self, remote: str, offset: int) -> bytes:
        try:
            with open(self._path(remote), "rb") as fh:
                fh.seek(offset)
                return fh.read()
        except OSError:
            return b""

    def write_text(self, remote: str, text: str) -> None:
        path = self._path(remote)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def remove_tree(self, remote: str) -> None:
        shutil.rmtree(self._path(remote), ignore_errors=True)

    # -- jobs -------------------------------------------------------------------

    def _spawn(self, args: list[str], log: Path, pid_file: Path) -> str:
        log.parent.mkdir(parents=True, exist_ok=True)
        detach = {"creationflags": 0x00000008} if os.name == "nt" else {"start_new_session": True}
        with open(log, "ab") as out:
            proc = subprocess.Popen(
                [self._python, str(WORKER_PATH), *args],
                stdout=out,
                stderr=subprocess.STDOUT,
                cwd=str(self.root),
                **detach,  # type: ignore[arg-type]
            )
        job_id = str(proc.pid)
        pid_file.write_text(job_id, encoding="utf-8")
        with self._lock:
            self._jobs[job_id] = proc
        return job_id

    def submit_task(self, remote_task_dir: str, *, name: str, walltime_minutes: int) -> str:
        task_dir = self._path(remote_task_dir)
        task_dir.mkdir(parents=True, exist_ok=True)
        return self._spawn(["--once", str(task_dir)], task_dir / "worker.out", task_dir / JOB_PID)

    def estimate_start(self, *, gpu_type: str, gpus: int, hours: float) -> datetime | None:
        """A subprocess starts now."""
        return datetime.now(UTC)

    def free_gpus(self) -> dict[str, tuple[int, int]] | None:
        """A subprocess has no GPU count to report."""
        return None

    def submit_lease(
        self,
        remote_session_dir: str,
        *,
        name: str,
        gpu_type: str,
        gpus: int,
        hours: float,
        idle_minutes: float,
        poll_s: float = 0.5,
    ) -> str:
        session_dir = self._path(remote_session_dir)
        (session_dir / "tasks").mkdir(parents=True, exist_ok=True)
        # A fresh lease must not read a previous one's stop file, and the manager must not
        # read the previous worker's lease.json as this lease's verdict.
        for stale in (session_dir / STOP_FILE, session_dir / LEASE_JSON):
            if stale.exists():
                stale.unlink()
        return self._spawn(
            ["--serve", str(session_dir), "--idle-minutes", str(idle_minutes), "--poll-s", str(poll_s)],
            session_dir / "worker.out",
            session_dir / JOB_PID,
        )

    def job_state(self, job_id: str) -> str:
        with self._lock:
            proc = self._jobs.get(job_id)
        if proc is not None:
            code = proc.poll()
            if code is None:
                return "RUNNING"
            if code == 0:
                return "COMPLETED"
            if code < 0 and -code in (signal.SIGTERM, signal.SIGKILL):
                return "CANCELLED"
            return "FAILED"
        # Another process submitted it: the process table is all we have.
        try:
            pid = int(job_id)
        except ValueError:
            return "GONE"
        return "RUNNING" if _pid_alive(pid) else "GONE"

    def cancel(self, job_id: str) -> None:
        with self._lock:
            proc = self._jobs.get(job_id)
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
            return
        try:
            pid = int(job_id)
        except ValueError:
            return
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    def wait(self, job_id: str, timeout: float | None = None) -> None:
        """Tests: block until the job exits."""
        with self._lock:
            proc = self._jobs.get(job_id)
        if proc is not None:
            proc.wait(timeout=timeout)


__all__ = ["JOB_PID", "LocalCluster"]
