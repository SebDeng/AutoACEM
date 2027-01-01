"""What the manager asks of a cluster, and nothing more.

Two implementations: ``LocalCluster`` (``local.py``) runs the worker as a
subprocess under a directory on this machine — the cluster of the test
suite and of development. ``SlurmOverSsh`` (``slurm.py``) speaks to a login node
over one SSH connection. The file protocol is identical, so the manager
cannot tell them apart. Remote paths are strings with ``/`` separators.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

WORKER_PATH = Path(__file__).with_name("worker.py")

#: Slurm's own words for a job that will never write ``done.json`` again.
JOB_TERMINAL_STATES: frozenset[str] = frozenset(
    {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "GONE"}
)


@runtime_checkable
class Cluster(Protocol):
    """A place that runs the worker and holds task folders."""

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def put_tree(self, local: Path, remote: str) -> int:
        """Copy a directory to the cluster; returns the bytes sent."""
        ...

    def get_files(self, remote: str, patterns: Sequence[str], local: Path) -> list[str]:
        """Bring back files under ``remote`` matching the glob patterns; returns their relative paths."""
        ...

    def read_text(self, remote: str) -> str | None:
        """A small remote file, or ``None`` when absent."""
        ...

    def read_from(self, remote: str, offset: int) -> bytes:
        """The bytes of a remote file past ``offset`` (a log tail); empty when absent."""
        ...

    def write_text(self, remote: str, text: str) -> None: ...

    def remove_tree(self, remote: str) -> None: ...

    def submit_task(self, remote_task_dir: str, *, name: str, walltime_minutes: int) -> str:
        """Run the worker on one task folder as its own job; returns the job id."""
        ...

    def estimate_start(self, *, gpu_type: str, gpus: int, hours: float) -> datetime | None:
        """The scheduler's own estimate of when such a job would start (``sbatch --test-only``); ``None`` if it has none."""
        ...

    def free_gpus(self) -> dict[str, tuple[int, int]] | None:
        """GPUs free now per type, ``{type: (free, total)}``; ``None`` where the question has no meaning."""
        ...

    def submit_lease(
        self,
        remote_session_dir: str,
        *,
        name: str,
        gpu_type: str,
        gpus: int,
        hours: float,
        idle_minutes: float,
    ) -> str:
        """Hold a GPU for the session: the worker in ``--serve`` mode as a job; returns the job id."""
        ...

    def job_state(self, job_id: str) -> str:
        """Slurm's state word for the job (``PENDING``, ``RUNNING``, ``COMPLETED`` …), ``GONE`` when unknown."""
        ...

    def cancel(self, job_id: str) -> None: ...


__all__ = ["JOB_TERMINAL_STATES", "WORKER_PATH", "Cluster"]
