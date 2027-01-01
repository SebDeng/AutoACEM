#!/usr/bin/env python3
"""AutoACEM compute worker: the node side of the file protocol.

Standard library only and Python 3.9-compatible on purpose, because a cluster's
system ``python3`` is often that old; and uploaded with every lease, so it can
never mismatch the client. Two modes:

    worker.py --once TASK_DIR
        Run one task: the script in its ``task.json``, stdout and stderr to
        ``log``, progress and a heartbeat to ``status.json``, the verdict to
        ``done.json``. Batch mode's job runs exactly this.

    worker.py --serve SESSION_DIR [--idle-minutes N] [--poll-s S]
        A lease: take tasks from ``SESSION_DIR/tasks/*`` as they appear, one
        at a time, until a ``stop`` file appears or no task has arrived for
        ``--idle-minutes``. The lease's own state goes to ``lease.json``.

The JSON shapes here are the contract with ``autoacem.compute.protocol``.
"""

import argparse
import glob
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

TASK_JSON = "task.json"
STATUS_JSON = "status.json"
DONE_JSON = "done.json"
LOG_NAME = "log"
OUTPUT_DIR = "output"
STOP_FILE = "stop"
LEASE_JSON = "lease.json"
CLAIMED_FILE = "claimed"
CANCEL_FILE = "cancel"


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def beat_json(path, payload):
    """A heartbeat write that may fail. A full filesystem (ENOSPC on a cluster's scratch) used to end
    every lease at once with nothing in the logs; the next beat is seconds away."""
    try:
        write_json(path, payload)
        return True
    except OSError:
        return False


def keep_json(path, payload, tries=60, wait_s=10.0):
    """A verdict write that has to land: tried again for ten minutes while the filesystem refuses it."""
    for _ in range(tries):
        if beat_json(path, payload):
            return True
        time.sleep(wait_s)
    return False


def log_line(log, raw):
    """A write to the task's log that may fail: the line is lost, the task and the lease are not."""
    try:
        log.write(raw)
        log.flush()
        return True
    except OSError:
        return False


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def gpu_name():
    """The GPU this process may use, by ``nvidia-smi``; ``None`` where there is none."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    names = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not names:
        return None
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        index = int(visible.split(",")[0]) if visible else 0
    except ValueError:
        index = 0
    return names[index] if 0 <= index < len(names) else names[0]


def _parse_progress(regex, line, progress):
    match = regex.search(line)
    if match is None:
        return False
    changed = False
    for name, text in match.groupdict().items():
        if text is None:
            continue
        try:
            value = int(text) if name in ("iteration", "niter") else float(text)
        except ValueError:
            continue
        if progress.get(name) != value:
            progress[name] = value
            changed = True
    return changed


def _list_outputs(task_dir):
    root = os.path.join(task_dir, OUTPUT_DIR)
    found = []
    for base, _dirs, files in os.walk(root):
        for name in files:
            found.append(os.path.relpath(os.path.join(base, name), task_dir).replace(os.sep, "/"))
    return sorted(found)


def _claim(task_dir):
    """Take a task nobody has started: an exclusive create of ``claimed``."""
    try:
        fd = os.open(os.path.join(task_dir, CLAIMED_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return False
    with os.fdopen(fd, "w") as fh:
        fh.write("%d %s %s\n" % (os.getpid(), socket.gethostname(), now_iso()))
    return True


def run_task(task_dir, gpu_index=None, claimed=False):
    """Run one task folder's script; returns the command's exit code.

    A task is taken once: ``--once`` claims it here, ``--serve`` claimed it
    already. A folder somebody else holds is left alone (exit 0, a line in
    the log), so a batch job and a lease that both reach a task run it once.
    """
    task = read_json(os.path.join(task_dir, TASK_JSON))
    if task is None:
        sys.stderr.write("worker: no readable %s in %s\n" % (TASK_JSON, task_dir))
        return 2
    if not claimed and not _claim(task_dir):
        with open(os.path.join(task_dir, LOG_NAME), "ab") as log:
            log.write(b"worker: task already claimed by another worker; leaving it\n")
        return 0
    os.makedirs(os.path.join(task_dir, OUTPUT_DIR), exist_ok=True)
    status_path = os.path.join(task_dir, STATUS_JSON)
    started = now_iso()
    t0 = time.time()
    status = {
        "state": "running",
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started_at": started,
        "heartbeat": started,
        "gpu": gpu_name(),
        "gpu_index": gpu_index,
        "progress": {},
        "worker_python": platform.python_version(),
    }
    beat_json(status_path, status)
    heartbeat_s = float(task.get("heartbeat_s") or 5.0)
    regex = re.compile(task["progress_regex"]) if task.get("progress_regex") else None
    script = "\n".join(task.get("script") or [])
    env = dict(os.environ)
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env["AUTOACEM_TASK_DIR"] = task_dir
    if os.name == "nt":
        popen_args = {"args": " && ".join(task.get("script") or []), "shell": True}
    else:
        popen_args = {"args": ["bash", "-lc", "set -e\n" + script]}
    with open(os.path.join(task_dir, LOG_NAME), "ab") as log:
        return _run_with_log(
            task_dir, log, status, status_path, started, t0, heartbeat_s, regex, env, popen_args
        )


def _run_with_log(task_dir, log, status, status_path, started, t0, heartbeat_s, regex, env, popen_args):
    """The part of ``run_task`` that needs the log open: run, pump, heartbeat, verdict."""
    progress = {}
    changed = threading.Event()
    try:
        proc = subprocess.Popen(
            cwd=task_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, **popen_args
        )
    except OSError as exc:
        log_line(log, ("worker: cannot start the task's shell: %s\n" % exc).encode())
        finished = now_iso()
        done = {
            "state": "failed", "exit_code": 127, "started_at": started, "finished_at": finished,
            "duration_s": time.time() - t0, "gpu": status["gpu"], "host": status["host"],
            "outputs": [], "error": str(exc),
        }
        keep_json(os.path.join(task_dir, DONE_JSON), done)
        status["state"] = "failed"
        beat_json(status_path, status)
        return 127

    def pump():
        for raw in iter(proc.stdout.readline, b""):
            log_line(log, raw)  # a lost line, never a dead reader: the pipe has to keep draining
            if regex is not None and _parse_progress(regex, raw.decode("utf-8", "replace"), progress):
                changed.set()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    last_beat = time.time()
    cancelled = False
    cancel_path = os.path.join(task_dir, CANCEL_FILE)
    while proc.poll() is None:
        time.sleep(0.25)
        if not cancelled and os.path.exists(cancel_path):
            # The operator withdrew the task: end the command, gently then not.
            cancelled = True
            log_line(log, b"worker: task cancelled by the operator; terminating\n")
            proc.terminate()
            for _ in range(40):
                if proc.poll() is not None:
                    break
                time.sleep(0.25)
            else:
                proc.kill()
        if changed.is_set() or time.time() - last_beat >= heartbeat_s:
            changed.clear()
            status["heartbeat"] = now_iso()
            status["progress"] = dict(progress)
            beat_json(status_path, status)
            last_beat = time.time()
    reader.join(timeout=30)
    exit_code = proc.returncode
    finished = now_iso()
    done = {
        "state": "cancelled" if cancelled else ("done" if exit_code == 0 else "failed"),
        "exit_code": exit_code,
        "started_at": started,
        "finished_at": finished,
        "duration_s": time.time() - t0,
        "gpu": status["gpu"],
        "host": status["host"],
        "outputs": _list_outputs(task_dir),
    }
    keep_json(os.path.join(task_dir, DONE_JSON), done)
    status["state"] = done["state"]
    status["progress"] = dict(progress)
    status["heartbeat"] = finished
    beat_json(status_path, status)
    return exit_code


def _next_task(session_dir):
    candidates = []
    for path in glob.glob(os.path.join(session_dir, "tasks", "*", TASK_JSON)):
        task_dir = os.path.dirname(path)
        if any(
            os.path.exists(os.path.join(task_dir, name))
            for name in (STATUS_JSON, DONE_JSON, CLAIMED_FILE, CANCEL_FILE)
        ):
            continue
        try:
            candidates.append((os.path.getmtime(path), task_dir))
        except OSError:
            continue
    for _mtime, task_dir in sorted(candidates):
        if _claim(task_dir):
            return task_dir
    return None


def serve(session_dir, idle_minutes, poll_s, gpu_index=None):
    """Hold the GPU for this session: run tasks as they arrive, leave when idle or told to."""
    lease_path = os.path.join(session_dir, LEASE_JSON)
    started = now_iso()
    lease = {
        "state": "active",
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "started_at": started,
        "heartbeat": started,
        "gpu": gpu_name(),
        "gpu_index": gpu_index,
        "idle_minutes": idle_minutes,
        "tasks_run": 0,
        "last_task_finished_at": None,
        "worker_python": platform.python_version(),
    }
    write_json(lease_path, lease)
    idle_since = time.time()
    reason = "walltime"

    def _terminated(signum, _frame):
        # Slurm's SIGTERM at the walltime (or a scancel): say so in lease.json
        # instead of vanishing. SIGKILL follows if we dawdle, so be quick.
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminated)
    try:
        while True:
            if os.path.exists(os.path.join(session_dir, STOP_FILE)):
                reason = "stop"
                break
            if time.time() - idle_since > idle_minutes * 60.0:
                reason = "idle"
                break
            task_dir = _next_task(session_dir)
            if task_dir is not None:
                lease["current_task"] = os.path.basename(task_dir)
                beat_json(lease_path, lease)
                run_task(task_dir, gpu_index, claimed=True)
                lease["tasks_run"] += 1
                lease["last_task_finished_at"] = now_iso()
                lease["current_task"] = None
                idle_since = time.time()
            else:
                time.sleep(poll_s)
            lease["heartbeat"] = now_iso()
            beat_json(lease_path, lease)
    except SystemExit:
        reason = "terminated"
        raise
    finally:
        lease["state"] = "released"
        lease["reason"] = reason
        lease["finished_at"] = now_iso()
        keep_json(lease_path, lease, tries=6)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="AutoACEM compute worker")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", metavar="TASK_DIR", help="run one task folder and exit")
    mode.add_argument("--serve", metavar="SESSION_DIR", help="hold the GPU and serve the queue")
    parser.add_argument("--idle-minutes", type=float, default=45.0)
    parser.add_argument("--poll-s", type=float, default=2.0)
    parser.add_argument("--gpu-index", type=int, default=None)
    args = parser.parse_args(argv)
    if args.once:
        return run_task(os.path.abspath(args.once), args.gpu_index)
    return serve(os.path.abspath(args.serve), args.idle_minutes, args.poll_s, args.gpu_index)


if __name__ == "__main__":
    sys.exit(main())
