"""The compute plane's owner: tasks in, artifacts out, the column never touched.

``ComputeManager`` sits beside ``RunManager`` (DESIGN §4.0) and owns remote
work the way the run manager owns the column: its own ledger under the
session's ``.autoacem/compute/``, its own events, no instrument access, any
number of tasks in flight. It never takes the run lock. One polling thread
at a bounded cadence reads job state and task status; nothing spins.

Two ways a task runs. **Batch mode**: the task is its own job on the cluster
— ``worker.py --once`` on its folder. **A lease**: one GPU job holding a
worker (``worker.py --serve``) that takes tasks from the session's queue
folder as they appear; while it is active a submitted task is written and
left for the worker, no job of its own. The lease's own record is one O(1)
file, ``lease.json``, beside the task folders; the worker keeps its twin on
the cluster and the manager reads it back at the poll cadence.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import __version__
from ..errors import ComputeError
from ..instrument.types import utc_now
from .cluster import JOB_TERMINAL_STATES, Cluster
from .config import ComputeConfig
from .kinds import KINDS, Kind
from .protocol import (
    CANCEL_FILE,
    DONE_JSON,
    INPUT_DIR,
    LEASE_JSON,
    LOG_NAME,
    OUTPUT_DIR,
    RESULT_JSON,
    STATUS_JSON,
    STOP_FILE,
    TASK_JSON,
    LeaseRecord,
    TaskProgress,
    TaskRecord,
    git_revision,
    new_task_id,
    read_json,
    task_json_for_worker,
    write_json_atomic,
)

if TYPE_CHECKING:
    from ..events import EventBus
    from ..session import Session

logger = logging.getLogger(__name__)

#: The client's own record of a task, beside the worker's ``task.json``.
RECORD_JSON = "record.json"
#: How much of a failed task's log the record quotes.
_ERROR_TAIL_BYTES = 2000


def final_only(patterns: Sequence[str], niter: int | None) -> list[str]:
    """The collect patterns with every ``model_iter`` glob pinned to the final iteration.

    A 256² multislice model is gigabytes, PtyRAD saves one every ``SAVE_ITERS``,
    and the link home runs at a few MB/s: bringing every save back can stall
    the poll for an hour per task. Intermediate saves stay on the
    cluster, where the task folder keeps them; the final model is what the
    import reads. With no known iteration count the patterns stand as written.
    """
    if niter is None:
        return list(patterns)
    pinned = []
    for pattern in patterns:
        if "model_iter*" in pattern:
            pinned.append(pattern.replace("model_iter*", f"model_iter{int(niter):04d}"))
        else:
            pinned.append(pattern)
    return pinned


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


class ComputeManager:
    def __init__(
        self,
        *,
        session: Session,
        cluster: Cluster,
        config: ComputeConfig,
        events: EventBus | None = None,
        kinds: Mapping[str, Kind] | None = None,
        remote_root: str | None = None,
    ) -> None:
        self._session = session
        self._cluster = cluster
        self._config = config
        self._events = events
        self._kinds: dict[str, Kind] = dict(KINDS if kinds is None else kinds)
        root = remote_root or config.remote_root or str(getattr(cluster, "root", ""))
        if not root:
            raise ComputeError("the compute plane needs a remote_root to keep sessions under")
        self._remote_root = root.rstrip("/")
        self._remote_session = f"{self._remote_root}/sessions/{session.compute_id}"
        self._local = session.compute_dir
        self._tasks_dir = self._local / "tasks"
        self._lease_path = self._local / LEASE_JSON
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._closed = False

    # -- identity -------------------------------------------------------------

    @property
    def config(self) -> ComputeConfig:
        return self._config

    @property
    def remote_session_dir(self) -> str:
        return self._remote_session

    def kinds(self) -> dict[str, Kind]:
        """The kinds this site can run: registered here AND given a command in the config."""
        return {name: kind for name, kind in self._kinds.items() if name in self._config.kinds}

    def describe(self) -> dict[str, Any]:
        return {
            "configured": True,
            "cluster": self._config.kind,
            "host": self._config.host,
            "partition": self._config.partition,
            "account": self._config.account,
            "remote_session_dir": self._remote_session,
            "kinds": sorted(self.kinds()),
            "gpu_types": list(self._config.gpu_types),
            "gpus": self._config.gpus,
            "default_lease_hours": self._config.default_lease_hours,
            "max_lease_hours": self._config.max_lease_hours,
            "idle_minutes": self._config.idle_minutes,
            "lease": self.lease().summary(),
            "tasks": [record.summary() for record in self.tasks()],
        }

    # -- paths ----------------------------------------------------------------

    def local_task_dir(self, task_id: str) -> Path:
        return self._tasks_dir / task_id

    def remote_task_dir(self, task_id: str) -> str:
        return f"{self._remote_session}/tasks/{task_id}"

    # -- ledger ---------------------------------------------------------------

    def _write(self, record: TaskRecord) -> None:
        write_json_atomic(self.local_task_dir(record.task_id) / RECORD_JSON, record.model_dump(mode="json"))

    def _read(self, task_id: str) -> TaskRecord | None:
        raw = read_json(self.local_task_dir(task_id) / RECORD_JSON)
        if raw is None:
            return None
        try:
            return TaskRecord.model_validate(raw)
        except ValueError:
            logger.warning("compute: unreadable record for task %s", task_id)
            return None

    def tasks(self) -> list[TaskRecord]:
        """Every task of this session, newest first: a directory scan, no index."""
        if not self._tasks_dir.is_dir():
            return []
        records = []
        for path in self._tasks_dir.iterdir():
            if path.is_dir():
                record = self._read(path.name)
                if record is not None:
                    records.append(record)
        records.sort(key=lambda r: (r.created_at, r.task_id), reverse=True)
        return records

    def task(self, task_id: str) -> TaskRecord | None:
        return self._read(task_id)

    def log_tail(self, task_id: str, *, offset: int = 0, limit: int = 65536) -> tuple[bytes, int]:
        """The local copy of a task's log past ``offset``; returns (bytes, next offset)."""
        path = self.local_task_dir(task_id) / LOG_NAME
        try:
            with open(path, "rb") as fh:
                fh.seek(max(0, offset))
                data = fh.read(max(0, limit))
                return data, fh.tell()
        except OSError:
            return b"", offset

    def _emit(self, kind: str, record: TaskRecord, **extra: Any) -> None:
        if self._events is None:
            return
        payload: dict[str, Any] = {
            "task_id": record.task_id,
            "kind": record.kind,
            "state": record.state,
            "session_id": record.session_id,
        }
        payload.update(extra)
        self._events.emit("compute", f"task.{kind}", payload)

    # -- submit -----------------------------------------------------------------

    def submit(self, kind_name: str, params: Mapping[str, Any]) -> TaskRecord:
        """Stage, upload and queue one task. Returns its record; never blocks on the cluster's queue."""
        if self._closed:
            raise ComputeError("the compute plane is closed")
        kind = self._kinds.get(kind_name)
        if kind is None:
            raise ComputeError(f"unknown compute kind {kind_name!r}; known: {sorted(self._kinds)}")
        cfg = self._config.kinds.get(kind_name)
        if cfg is None:
            raise ComputeError(
                f"kind {kind_name!r} has no command in this site's compute.kinds; "
                "the site config says how it runs, the API only names it"
            )
        try:
            validated = kind.Params.model_validate(dict(params))
        except ValueError as exc:
            raise ComputeError(f"{kind_name} parameters: {exc}") from exc
        task_id = new_task_id(kind_name)
        local = self.local_task_dir(task_id)
        remote = self.remote_task_dir(task_id)
        local.mkdir(parents=True, exist_ok=False)
        try:
            staging = kind.stage(validated, session=self._session, task_dir=local, remote_task_dir=remote)
        except Exception as exc:
            raise ComputeError(f"{kind_name}: staging failed: {exc}") from exc
        record = TaskRecord(
            task_id=task_id,
            kind=kind_name,
            params=validated.model_dump(mode="json"),
            state="staged",
            session_id=self._session.compute_id,
            created_at=utc_now(),
            remote_dir=remote,
            script=kind.script(validated, cfg=cfg, remote_task_dir=remote),
            collect=list(kind.collect),
            progress_regex=cfg.progress_regex or kind.default_progress_regex,
            progress=TaskProgress(niter=kind.niter(validated)),
            autoacem_version=__version__,
            client_revision=git_revision(),
        )
        with self._lock:
            self._write(record)
            self._emit("staged", record, staging=staging)
            bytes_sent = 0
            if (local / INPUT_DIR).is_dir():
                bytes_sent = self._cluster.put_tree(local / INPUT_DIR, f"{remote}/{INPUT_DIR}")
            self._cluster.write_text(f"{remote}/{TASK_JSON}", json.dumps(task_json_for_worker(record)))
            if self.lease().state == "queued":
                # A lease requested moments ago may have started since the last poll: look once
                # before deciding, or the task becomes a job of its own beside an idle worker.
                try:
                    self._poll_lease()
                except Exception as exc:  # noqa: BLE001 - routing falls back to a job of its own
                    logger.warning("lease poll before submit failed: %s", exc)
            if self.lease().state == "active":
                # The held worker takes it from the queue folder; no job of its own.
                record = record.model_copy(update={"state": "queued", "job_id": None, "job_state": "LEASE"})
                self._write(record)
                self._emit("queued", record, job_id=None, bytes_sent=bytes_sent, via="lease")
                return record
            job_id = self._cluster.submit_task(
                remote, name=f"autoacem-{task_id}", walltime_minutes=cfg.walltime_minutes
            )
            record = record.model_copy(update={"state": "queued", "job_id": job_id, "job_state": "PENDING"})
            self._write(record)
            self._emit("queued", record, job_id=job_id, bytes_sent=bytes_sent, via="job")
        return record

    # -- the lease ----------------------------------------------------------------

    def lease(self) -> LeaseRecord:
        raw = read_json(self._lease_path)
        if raw is None:
            return LeaseRecord()
        try:
            return LeaseRecord.model_validate(raw)
        except ValueError:
            logger.warning("compute: unreadable lease record at %s", self._lease_path)
            return LeaseRecord()

    def _write_lease(self, lease: LeaseRecord, event: str | None = None, **extra: Any) -> LeaseRecord:
        write_json_atomic(self._lease_path, lease.model_dump(mode="json"))
        if event is not None and self._events is not None:
            payload: dict[str, Any] = {"session_id": self._session.compute_id}
            payload.update(lease.summary())
            payload.update(extra)
            self._events.emit("compute", f"lease.{event}", payload)
        return lease

    def estimate_starts(self, hours: float | None = None) -> dict[str, datetime | None]:
        """The scheduler's start estimate per acceptable GPU type, for the *Request GPU* menu."""
        hours = self._config.default_lease_hours if hours is None else hours
        estimates: dict[str, datetime | None] = {}
        for gpu_type in self._config.gpu_types:
            try:
                estimates[gpu_type] = self._cluster.estimate_start(
                    gpu_type=gpu_type, gpus=self._config.gpus, hours=hours
                )
            except Exception:
                logger.exception("compute: estimating a start for %s failed", gpu_type)
                estimates[gpu_type] = None
        return estimates

    def free_gpus(self) -> dict[str, tuple[int, int]] | None:
        """GPUs free now for each acceptable type, in the site's order: ``{type: (free, total)}``.

        A type the partition does not have reads ``(0, 0)``; ``None`` when the cluster
        cannot count (the local stand-in). Errors reach the caller: a menu says why.
        """
        counts = self._cluster.free_gpus()
        if counts is None:
            return None
        return {gpu_type: counts.get(gpu_type, (0, 0)) for gpu_type in self._config.gpu_types}

    def request_lease(self, *, gpu_type: str | None = None, hours: float | None = None) -> LeaseRecord:
        """Hold a GPU for the session: a worker job that serves the queue until idle, released or out of time."""
        if self._closed:
            raise ComputeError("the compute plane is closed")
        current = self.lease()
        if current.is_held:
            raise ComputeError(f"a lease is already {current.state} (job {current.job_id}); release it first")
        gpu_type = gpu_type or self._config.gpu_types[0]
        if gpu_type not in self._config.gpu_types:
            raise ComputeError(
                f"GPU type {gpu_type!r} is not in this site's acceptable set {list(self._config.gpu_types)}"
            )
        hours = self._config.default_lease_hours if hours is None else float(hours)
        if not 0 < hours <= self._config.max_lease_hours:
            raise ComputeError(f"a lease runs between 0 and {self._config.max_lease_hours:g} hours, not {hours:g}")
        with self._lock:
            try:
                estimate = self._cluster.estimate_start(gpu_type=gpu_type, gpus=self._config.gpus, hours=hours)
            except Exception:  # noqa: BLE001
                estimate = None
            job_id = self._cluster.submit_lease(
                self._remote_session,
                name=f"autoacem-lease-{self._session.compute_id[-8:]}",
                gpu_type=gpu_type,
                gpus=self._config.gpus,
                hours=hours,
                idle_minutes=self._config.idle_minutes,
            )
            lease = LeaseRecord(
                state="queued",
                job_id=job_id,
                job_state="PENDING",
                gpu_type=gpu_type,
                gpus=self._config.gpus,
                hours=hours,
                idle_minutes=self._config.idle_minutes,
                requested_at=utc_now(),
                estimated_start=estimate,
            )
            return self._write_lease(lease, "queued")

    def release_lease(self) -> LeaseRecord:
        """Let the GPU go: the worker finishes the task in hand and exits; the job is cancelled as the backstop."""
        with self._lock:
            lease = self.lease()
            if not lease.is_held:
                return lease
            if lease.state == "active":
                self._cluster.write_text(f"{self._remote_session}/{STOP_FILE}", utc_now().isoformat())
                lease = lease.model_copy(update={"state": "releasing"})
                return self._write_lease(lease, "releasing")
            # Never started: cancelling the job is the whole release.
            if lease.job_id is not None:
                self._cluster.cancel(lease.job_id)
            lease = lease.model_copy(update={"state": "released", "reason": "cancelled", "finished_at": utc_now()})
            return self._write_lease(lease, "released")

    def _poll_lease(self) -> LeaseRecord | None:
        lease = self.lease()
        if lease.state == "lost" and lease.job_id is not None:
            # A lease is lost when its job ended without the worker's word. If the job turns
            # out alive, the verdict was the ledger's, not the cluster's (an outage read as
            # GONE), and the lease comes back as what the job is.
            job_state = self._cluster.job_state(lease.job_id)
            if job_state not in ("RUNNING", "PENDING"):
                return None
            lease = lease.model_copy(
                update={
                    "state": "active" if job_state == "RUNNING" else "queued",
                    "job_state": job_state,
                    "finished_at": None,
                    "reason": None,
                    "error": None,
                }
            )
            self._write_lease(lease, "recovered")
        if not lease.is_held:
            return None
        update: dict[str, Any] = {}
        event: str | None = None
        remote = _loads(self._cluster.read_text(f"{self._remote_session}/{LEASE_JSON}"))
        job_state = self._cluster.job_state(lease.job_id) if lease.job_id is not None else "GONE"
        if job_state != lease.job_state:
            update["job_state"] = job_state
        # The remote record must be THIS lease's: a previous worker's lease.json (a released
        # verdict, another job id) says nothing about a lease that has not started yet.
        remote_started = _parse_dt(remote.get("started_at")) if remote is not None else None
        fresh = (
            remote is not None
            and (remote.get("job_id") is None or str(remote.get("job_id")) == str(lease.job_id))
            and (
                (lease.started_at is None and (remote_started is None or lease.requested_at is None or remote_started >= lease.requested_at))
                or (lease.started_at is not None and remote_started == lease.started_at)
            )
        )
        if remote is not None and fresh:
            for name in ("host", "gpu", "tasks_run", "current_task"):
                if remote.get(name) != getattr(lease, name) and (name != "tasks_run" or remote.get(name) is not None):
                    update[name] = remote.get(name)
            if remote.get("last_task_finished_at"):
                update["last_task_finished_at"] = _parse_dt(remote["last_task_finished_at"])
            if remote.get("state") == "active" and lease.state == "queued":
                started = _parse_dt(remote.get("started_at")) or utc_now()
                update["state"] = "active"
                update["started_at"] = started
                if lease.hours:
                    update["ends_at"] = started + timedelta(hours=lease.hours)
                event = "active"
            elif remote.get("state") == "released":
                reason = str(remote.get("reason") or "released")
                update["state"] = "expired" if reason in ("walltime", "terminated") else "released"
                update["reason"] = reason
                update["finished_at"] = _parse_dt(remote.get("finished_at")) or utc_now()
                event = update["state"]
        if event is None and job_state in JOB_TERMINAL_STATES:
            if lease.state == "releasing":
                update["state"] = "released"
                update["reason"] = "cancelled"
                event = "released"
            elif job_state == "TIMEOUT":
                update["state"] = "expired"
                update["reason"] = "walltime"
                event = "expired"
            else:
                update["state"] = "lost"
                update["reason"] = job_state
                update["error"] = f"the lease's job ended ({job_state}) without the worker saying so"
                event = "lost"
            update["finished_at"] = utc_now()
        if not update:
            return None
        lease = lease.model_copy(update=update)
        self._write_lease(lease, event)
        if event == "active":
            self._coalesce_onto_lease()
        return lease

    def _coalesce_onto_lease(self) -> None:
        """Tasks still waiting for a job of their own go to the held worker instead."""
        for record in self.tasks():
            if record.state == "queued" and record.job_id is not None and record.job_state == "PENDING":
                if self._cluster.job_state(record.job_id) != "PENDING":
                    continue
                self._cluster.cancel(record.job_id)
                updated = record.model_copy(update={"job_id": None, "job_state": "LEASE"})
                self._write(updated)
                self._emit("queued", updated, via="lease", coalesced=True)

    # -- poll -------------------------------------------------------------------

    def poll(self, *, collect: bool = True) -> list[TaskRecord]:
        """One bounded pass over the tasks in flight; returns the records that changed.

        ``collect=False`` refreshes progress, logs and the lease without bringing
        any finished task's outputs home: a finished task stays in flight until a
        collecting poll. A submitter that only needs to know which leases are
        active must not wait behind a multi-gigabyte download.
        """
        changed: list[TaskRecord] = []
        with self._lock:
            try:
                self._poll_lease()
            except Exception:
                logger.exception("compute: polling the lease failed")
            for record in self.tasks():
                if record.is_terminal or record.state == "staged":
                    continue
                try:
                    updated = self._poll_one(record, collect=collect)
                except Exception:
                    logger.exception("compute: polling task %s failed", record.task_id)
                    continue
                if updated is not None:
                    changed.append(updated)
        return changed

    def _poll_one(self, record: TaskRecord, *, collect: bool = True) -> TaskRecord | None:
        remote = record.remote_dir
        local = self.local_task_dir(record.task_id)
        update: dict[str, Any] = {}
        events: list[tuple[str, dict[str, Any]]] = []
        status_text = self._cluster.read_text(f"{remote}/{STATUS_JSON}")
        status = _loads(status_text)
        if status is not None:
            progress = dict(status.get("progress") or {})
            merged = TaskProgress(
                iteration=progress.get("iteration", record.progress.iteration),
                niter=progress.get("niter", record.progress.niter),
                loss=progress.get("loss", record.progress.loss),
            )
            if merged != record.progress:
                update["progress"] = merged
                events.append(("progress", {"progress": merged.model_dump()}))
            for name in ("host", "gpu"):
                if status.get(name) and status.get(name) != getattr(record, name):
                    update[name] = status[name]
            if record.started_at is None and status.get("started_at"):
                update["started_at"] = _parse_dt(status["started_at"])
            if record.state == "queued":
                update["state"] = "running"
                events.append(("running", {"host": status.get("host"), "gpu": status.get("gpu")}))
        tail = self._cluster.read_from(f"{remote}/{LOG_NAME}", record.log_offset)
        if tail:
            with open(local / LOG_NAME, "ab") as fh:
                fh.write(tail)
            update["log_offset"] = record.log_offset + len(tail)
        done = _loads(self._cluster.read_text(f"{remote}/{DONE_JSON}"))
        if done is not None and not collect:
            pass  # finished on the cluster; a collecting poll brings it home and judges it
        elif done is not None:
            update["exit_code"] = done.get("exit_code")
            update["finished_at"] = _parse_dt(done.get("finished_at")) or utc_now()
            if done.get("gpu") and not update.get("gpu", record.gpu):
                update["gpu"] = done["gpu"]
            brought = self._cluster.get_files(
                f"{remote}/{OUTPUT_DIR}", final_only(record.collect, record.progress.niter), local / OUTPUT_DIR
            )
            if done.get("state") == "done":
                candidate = record.model_copy(update=update)
                try:
                    result = self._kinds[record.kind].import_(candidate, session=self._session, task_dir=local)
                except Exception as exc:  # noqa: BLE001 — an import failure is the task's failure, recorded
                    update["state"] = "failed"
                    update["error"] = f"import failed: {exc}"
                    events.append(("failed", {"error": update["error"], "collected": brought}))
                else:
                    write_json_atomic(local / RESULT_JSON, result)
                    update["state"] = "imported"
                    update["result"] = result
                    events.append(("imported", {"result": result, "collected": brought}))
            else:
                update["state"] = "failed"
                update["error"] = self._failure_text(done, local)
                events.append(("failed", {"error": update["error"], "collected": brought}))
        elif record.job_id is not None:
            job_state = self._cluster.job_state(record.job_id)
            if job_state != record.job_state:
                update["job_state"] = job_state
            if job_state in JOB_TERMINAL_STATES:
                update["state"] = "lost"
                update["finished_at"] = utc_now()
                update["error"] = f"the job ended ({job_state}) without writing a done record"
                events.append(("lost", {"job_state": job_state}))
        elif record.job_state == "LEASE" and status is None:
            # Waiting for the held worker; a lease that is gone takes the task with it.
            lease = self.lease()
            if not lease.is_held:
                update["state"] = "lost"
                update["finished_at"] = utc_now()
                update["error"] = f"the lease ended ({lease.reason or lease.state}) before the worker took this task"
                events.append(("lost", {"lease": lease.state}))
        if not update:
            return None
        updated = record.model_copy(update=update)
        self._write(updated)
        for kind, payload in events:
            self._emit(kind, updated, **payload)
        return updated

    def _failure_text(self, done: dict[str, Any], local: Path) -> str:
        head = f"exit code {done.get('exit_code')}"
        if done.get("error"):
            head += f": {done['error']}"
        try:
            with open(local / LOG_NAME, "rb") as fh:
                fh.seek(0, 2)
                size = fh.tell()
                fh.seek(max(0, size - _ERROR_TAIL_BYTES))
                tail = fh.read().decode("utf-8", "replace").strip()
        except OSError:
            tail = ""
        return f"{head}\n{tail}" if tail else head

    # -- cancel -----------------------------------------------------------------

    def cancel(self, task_id: str) -> TaskRecord:
        with self._lock:
            record = self._read(task_id)
            if record is None:
                raise ComputeError(f"no such task: {task_id}")
            if record.is_terminal:
                return record
            if record.job_id is not None:
                self._cluster.cancel(record.job_id)
            else:
                # A lease task has no job of its own: the marker tells the worker to leave it,
                # or to end it if it is already running.
                self._cluster.write_text(f"{record.remote_dir}/{CANCEL_FILE}", "cancelled by the operator\n")
            record = record.model_copy(
                update={"state": "cancelled", "finished_at": utc_now(), "error": "cancelled by the operator"}
            )
            self._write(record)
            self._emit("cancelled", record)
            return record

    # -- the polling thread -------------------------------------------------------

    def start(self) -> None:
        """Poll at the config's cadence on a daemon thread until ``stop``."""
        with self._lock:
            if self._thread is not None:
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="autoacem-compute-poll", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._config.poll_s):
            try:
                self.poll()
            except Exception:
                logger.exception("compute: poll pass failed")

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5)
        self._thread = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop()
        self._cluster.close()


def _loads(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        raw = json.loads(text)
    except ValueError:
        return None
    return raw if isinstance(raw, dict) else None


__all__ = ["RECORD_JSON", "ComputeManager"]
