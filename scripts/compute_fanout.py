"""Fan a list of compute tasks out over several leases, one session per lease.

The compute plane holds ONE lease per session (``ComputeManager`` keeps a single
``lease.json``), so parallel GPUs are parallel sessions. This script is the
submitter that rotates over them: every task goes to the next session whose lease
reads active, queued leases are skipped until they start, and a session with no
lease at all is left alone.

    uv run python scripts/compute_fanout.py --config configs/local/twin-cluster.yaml \\
        --session outputs/fanout/one outputs/fanout/two ... \\
        --tasks tasks.jsonl [--dry-run] [--wait] [--check-raw] [--ledger done.jsonl]

``tasks.jsonl`` holds one task per line, ``{"kind": ..., "params": {...}}``; a
``label`` field is echoed beside the task id and other fields are ignored.
``--status`` prints each session's lease and task counts and submits nothing.
``--wait`` keeps polling for an active lease when none is (a batch submitted while
the leases are still queued); without it the script stops at the first task it
cannot place and says how many are left.

Two guards for a batch whose data arrive by another route (rclone to scratch):
``--check-raw`` asks the cluster, over whatever transport the site config sets,
whether each task's ``params.raw`` exists and skips the ones that do not, so the
same file can be run again as folders land; and ``--ledger FILE`` records every submitted
label and skips labels already in it, so running it again never submits twice.
Sessions are used in the order given; put the faster GPUs first.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from autoacem.compute import create_manager
from autoacem.compute.slurm import make_transport
from autoacem.config import load_config
from autoacem.errors import ComputeError
from autoacem.events import EventBus
from autoacem.session import Session


def _open(config_path: Path, session_path: Path):
    config = load_config(config_path)
    if config.compute is None:
        raise SystemExit(f"{config_path}: no compute block")
    events = EventBus()
    door = session_path / ".acem"
    session = Session.open(door, events=events) if door.exists() else Session.scratch(session_path, events=events)
    return create_manager(config.compute, session, events)


def lease_states(managers) -> dict[str, str]:
    states = {}
    for name, manager in managers.items():
        try:
            manager.poll(collect=False)  # which leases are active, without waiting behind a download
        except (ComputeError, OSError, subprocess.SubprocessError) as error:
            # A lapsed login or a dead master: report it, do not stop the batch.
            states[name] = f"unreachable ({error})"
            continue
        states[name] = manager.lease().state
    return states


#: An EMPAD raw is float32 frames of 130 rows (128 of signal, two of metadata) by 128 columns.
EMPAD_FRAME_BYTES = 130 * 128 * 4


def expected_raw_bytes(params_path: Path) -> int | None:
    """The raw's size the parameter file implies: frames x the EMPAD frame, or None if it says nothing."""
    try:
        import yaml

        doc = yaml.safe_load(Path(params_path).expanduser().read_text(encoding="utf-8"))
        shape = doc["init_params"]["meas_params"]["shape"]
        return int(shape[0]) * EMPAD_FRAME_BYTES
    except (OSError, KeyError, TypeError, ValueError):
        return None


def raws_present(transport, raws: dict[str, int | None]) -> dict[str, bool]:
    """Which of these cluster paths are complete, in one round trip over ``transport``.

    A transfer that resumes (``rsync --partial``) leaves a truncated file under
    the final name, so a raw counts as present only at the size its parameter
    file implies; a raw whose size is unknown counts on existence alone.
    """
    if not raws:
        return {}
    script = "; ".join(f'if [ -f "{r}" ]; then echo "$(stat -c %s "{r}") {r}"; else echo "- {r}"; fi' for r in raws)
    done = transport.run(["bash", "-c", script], timeout=120)
    out = subprocess.CompletedProcess(
        done.args, done.returncode, done.stdout.decode(errors="replace"), done.stderr.decode(errors="replace")
    )
    if out.returncode != 0 and not out.stdout:
        raise SystemExit(f"{transport.describe()} failed: {out.stderr.strip()}")
    present = {}
    for line in out.stdout.splitlines():
        size, _, path = line.partition(" ")
        if size == "-":
            present[path] = False
        elif raws.get(path) is None:
            present[path] = True
        else:
            present[path] = int(size) == raws[path]
    return present


def has_lease_margin(lease, minutes: float, *, now: datetime | None = None) -> bool:
    """Whether an active lease still has at least ``minutes`` before its walltime.

    A task placed on a lease about to end is lost with it, so a submitter can ask
    for a margin; a lease whose end is unknown passes.
    """
    if lease.state != "active":
        return False
    if minutes <= 0 or lease.ends_at is None:
        return True
    ends = lease.ends_at if lease.ends_at.tzinfo is not None else lease.ends_at.replace(tzinfo=UTC)
    return ends - (now or datetime.now(UTC)) >= timedelta(minutes=minutes)


def read_ledger(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    return {json.loads(line)["label"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--session", nargs="+", required=True, type=Path, help="session folders, one per lease, fastest first")
    ap.add_argument("--tasks", type=Path, default=None, help="JSONL of {kind, params, label?}")
    ap.add_argument("--status", action="store_true", help="print lease states and task counts, submit nothing")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait", action="store_true", help="poll until a lease is active rather than stopping")
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument(
        "--check-raw",
        action="store_true",
        help="skip tasks whose params.raw is not complete on the cluster (asked over the site config's transport)",
    )
    ap.add_argument("--ledger", type=Path, default=None, help="JSONL of submitted labels; skips labels already in it")
    ap.add_argument(
        "--min-lease-minutes",
        type=float,
        default=0.0,
        help="only place tasks on leases with at least this long before their walltime",
    )
    ap.add_argument(
        "--max-submit",
        type=int,
        default=None,
        help="stop after this many submissions (a long list is fed over several passes so a pass stays short)",
    )
    args = ap.parse_args(argv)

    managers = {str(p): _open(args.config, p) for p in args.session}
    states = lease_states(managers)
    if args.status or args.tasks is None:
        for name, state in states.items():
            tasks = managers[name].tasks()
            running = sum(1 for t in tasks if t.state == "running")
            queued = sum(1 for t in tasks if t.state in ("queued", "staged"))
            done = sum(1 for t in tasks if t.state == "imported")
            print(f"{name}: lease {state}; {running} running, {queued} queued, {done} imported, {len(tasks)} total")
        return 0

    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, task in enumerate(tasks):
        task.setdefault("label", f"task {index}")
    done_labels = read_ledger(args.ledger)
    if done_labels:
        skipped = [t["label"] for t in tasks if t["label"] in done_labels]
        tasks = [t for t in tasks if t["label"] not in done_labels]
        print(f"ledger: {len(skipped)} already submitted, skipped ({', '.join(skipped)})")
    if args.check_raw:
        raws = {
            str(t["params"]["raw"]): expected_raw_bytes(Path(t["params"]["params"])) if t["params"].get("params") else None
            for t in tasks
            if t["params"].get("raw")
        }
        transport = make_transport(load_config(args.config).compute)
        present = raws_present(transport, raws)
        missing = [t["label"] for t in tasks if t["params"].get("raw") and not present.get(str(t["params"]["raw"]), False)]
        tasks = [t for t in tasks if not t["params"].get("raw") or present.get(str(t["params"]["raw"]), False)]
        print(f"raw check over {transport.describe()}: {len(missing)} not complete on the cluster yet, skipped ({', '.join(missing)})")
    order = list(managers)
    cursor = 0
    placed = 0
    for index, task in enumerate(tasks):
        if args.max_submit is not None and placed >= args.max_submit:
            print(f"pass limit {args.max_submit} reached; {len(tasks) - index} task(s) left for the next pass")
            break
        while True:
            active = [
                name
                for name in order
                if states.get(name) == "active"
                and has_lease_margin(managers[name].lease(), args.min_lease_minutes)
            ]
            if active:
                break
            if not args.wait:
                print(f"no active lease; {len(tasks) - index} task(s) not submitted", file=sys.stderr)
                return 1
            print(f"no active lease ({states}); polling again in {args.poll_s:.0f} s", flush=True)
            time.sleep(args.poll_s)
            states = lease_states(managers)
        # The least-loaded ACTIVE session, ties in the order given: a rotation that only counted
        # within one run would send the single task of every short run to the first session,
        # so the choice is by what each worker already holds, which survives across runs.
        loads = {name: sum(1 for t in managers[name].tasks() if not t.is_terminal) for name in active}
        name = min(active, key=lambda n: (loads[n], active.index(n)))
        cursor += 1
        label = task["label"]
        if args.dry_run:
            print(f"{label} -> {name} ({task['kind']} {json.dumps(task['params'])[:100]})")
            continue
        record = managers[name].submit(task["kind"], task["params"])
        placed += 1
        print(f"{label} -> {name}: {record.task_id}", flush=True)
        if args.ledger is not None:
            with args.ledger.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"label": label, "session": name, "task_id": record.task_id}) + "\n")
        # A lease can end between submissions; refresh the picture every few tasks.
        if placed % max(1, len(active)) == 0:
            states = lease_states(managers)
    print(f"{placed} of {len(tasks)} submitted over {len([s for s in states.values() if s == 'active'])} active lease(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
