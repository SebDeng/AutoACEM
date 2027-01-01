"""The file protocol between the client and the worker, and the records it carries.

One folder per task, on both sides::

    tasks/<task_id>/
      task.json      written by the client: kind, params, the script the worker runs
      input/         what the kind staged (an EMPAD-layout dataset, say)
      status.json    written by the worker: state, progress, heartbeat
      log            appended by the worker: the command's stdout and stderr
      output/        what the command wrote
      done.json      written by the worker last: exit status, timings, outputs
      result.json    written by the client after import: what came of it

Nothing is rewritten that grows with the task count; there is no index, a
listing is a directory scan (DESIGN §3.11's growth discipline). The worker
side of this protocol is ``worker.py`` — standard library only, so the file
names and JSON shapes here are the whole contract between the two.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..instrument.types import utc_now

TASK_JSON = "task.json"
STATUS_JSON = "status.json"
DONE_JSON = "done.json"
RESULT_JSON = "result.json"
LOG_NAME = "log"
INPUT_DIR = "input"
OUTPUT_DIR = "output"
STOP_FILE = "stop"
LEASE_JSON = "lease.json"
CLAIMED_FILE = "claimed"
#: Written into a task folder to withdraw it: an unclaimed task is left alone, a
#: running one is terminated (the worker honours it between heartbeats).
CANCEL_FILE = "cancel"

TaskState = Literal[
    "staged", "queued", "running", "done", "failed", "lost", "cancelled", "imported"
]
TERMINAL_STATES: frozenset[str] = frozenset({"failed", "lost", "cancelled", "imported"})


def new_task_id(kind: str) -> str:
    """``<kind>-<stamp>-<hex6>``, the store's own key shape, so a listing sorts by time."""
    stamp = utc_now().strftime("%Y%m%dT%H%M%S")
    return f"{kind}-{stamp}-{secrets.token_hex(3)}"


def write_json_atomic(path: Path, payload: Any) -> None:
    """A temp file beside the target, then replace: a reader never sees half a record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=None, default=str), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    """The file's JSON object, or ``None`` when absent or half-written."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def git_revision(root: Path | None = None) -> str:
    """The checkout's short revision, or ``unknown`` — provenance, never a gate here."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=None if root is None else str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


class TaskProgress(BaseModel):
    model_config = ConfigDict(frozen=True)

    iteration: int | None = None
    niter: int | None = None
    loss: float | None = None

    @property
    def fraction(self) -> float | None:
        if self.iteration is None or not self.niter:
            return None
        return max(0.0, min(1.0, self.iteration / self.niter))


class TaskRecord(BaseModel):
    """One task, as the client keeps it: rewritten per state change, O(1) in size."""

    model_config = ConfigDict(frozen=True)

    task_id: str
    kind: str
    params: dict[str, Any]
    state: TaskState = "staged"
    session_id: str
    created_at: datetime
    #: Where the task lives on the cluster (or under the local cluster's root).
    remote_dir: str
    #: The lines the worker runs, in order, in the task's folder.
    script: list[str]
    #: Glob patterns under ``output/`` the client brings back.
    collect: list[str] = Field(default_factory=list)
    progress_regex: str | None = None
    #: Batch mode: the job that runs this task. A lease's task has none.
    job_id: str | None = None
    job_state: str | None = None
    host: str | None = None
    gpu: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    error: str | None = None
    progress: TaskProgress = TaskProgress()
    #: Bytes of the remote log already appended to the local copy.
    log_offset: int = 0
    #: Provenance: what staged it.
    autoacem_version: str
    client_revision: str
    #: What the import produced (a series key, a file), by name.
    result: dict[str, Any] | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def summary(self) -> dict[str, Any]:
        """What the API and the panel show: scalars only."""
        data = self.model_dump(mode="json", exclude={"script", "params", "collect"})
        data["fraction"] = self.progress.fraction
        data["params"] = {k: v for k, v in self.params.items() if not isinstance(v, (list, dict))}
        return data


LeaseState = Literal["none", "queued", "active", "releasing", "released", "expired", "lost"]
LEASE_TERMINAL: frozenset[str] = frozenset({"none", "released", "expired", "lost"})


class LeaseRecord(BaseModel):
    """The session's held GPU, as the client keeps it: one O(1) file, rewritten per change.

    ``queued`` is a job waiting for its GPU; ``active`` a worker serving the
    queue; ``releasing`` a stop asked for and not yet honoured; ``released``
    the worker left (idle or told to); ``expired`` the walltime ended it;
    ``lost`` the job vanished without the worker saying goodbye.
    """

    model_config = ConfigDict(frozen=True)

    state: LeaseState = "none"
    job_id: str | None = None
    job_state: str | None = None
    gpu_type: str | None = None
    gpus: int = 1
    hours: float | None = None
    idle_minutes: int | None = None
    requested_at: datetime | None = None
    #: The scheduler's estimate at request time, if it gave one.
    estimated_start: datetime | None = None
    started_at: datetime | None = None
    #: When the walltime ends, from ``started_at`` and ``hours``.
    ends_at: datetime | None = None
    finished_at: datetime | None = None
    host: str | None = None
    gpu: str | None = None
    tasks_run: int = 0
    last_task_finished_at: datetime | None = None
    current_task: str | None = None
    #: Why it ended: ``idle``, ``stop``, ``walltime``, ``terminated``, or the job state.
    reason: str | None = None
    error: str | None = None

    @property
    def is_held(self) -> bool:
        return self.state in ("queued", "active", "releasing")

    def summary(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data["held"] = self.is_held
        return data


def task_json_for_worker(record: TaskRecord, *, heartbeat_s: float = 5.0) -> dict[str, Any]:
    """The subset of a task the worker reads. Its keys are the worker's contract."""
    return {
        "task_id": record.task_id,
        "kind": record.kind,
        "script": list(record.script),
        "progress_regex": record.progress_regex,
        "collect": list(record.collect),
        "heartbeat_s": heartbeat_s,
        "session_id": record.session_id,
        "autoacem_version": record.autoacem_version,
        "client_revision": record.client_revision,
    }


__all__ = [
    "CLAIMED_FILE",
    "DONE_JSON",
    "INPUT_DIR",
    "LEASE_JSON",
    "LEASE_TERMINAL",
    "LOG_NAME",
    "OUTPUT_DIR",
    "RESULT_JSON",
    "STATUS_JSON",
    "STOP_FILE",
    "TASK_JSON",
    "TERMINAL_STATES",
    "LeaseRecord",
    "LeaseState",
    "TaskProgress",
    "TaskRecord",
    "TaskState",
    "git_revision",
    "new_task_id",
    "read_json",
    "task_json_for_worker",
    "write_json_atomic",
]
