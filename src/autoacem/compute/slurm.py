"""The real cluster: Slurm on a login node, reached over the operator's own SSH.

Transport first, Slurm second. ``OpenSshTransport`` shells out to the
system ``ssh``/``rsync`` with ``BatchMode=yes`` — it never prompts, so it
never hangs — and rides whatever multiplexing the operator's ``ssh_config``
gives that host. On macOS and Linux that is a ``ControlMaster`` socket the
operator opened with one login; a lapsed socket is a one-line refusal naming
the command to run, not a traceback. Windows OpenSSH has no ControlMaster, so
there the second implementation of ``SshTransport`` does the multiplexing itself:
``HeldTransport`` (``login.py``) rides the one ``asyncssh`` login
``autoacem compute login`` holds. ``make_transport`` picks between them by the
config's ``transport``; nothing above it changes.

``SlurmOverSsh`` is the ``Cluster`` the manager drives: typed
``--gpus=<type>:<n>`` requests (a partition may refuse untyped
ones), ``sbatch --parsable`` for job ids,
``squeue``/``sacct`` for job state, ``sbatch --test-only`` for the
scheduler's own start estimate, the worker uploaded once per session
folder and run with the node's ``python3``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import re
import shlex
import shutil
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Protocol

from ..errors import ComputeError
from .cluster import WORKER_PATH
from .config import ComputeConfig
from .protocol import LEASE_JSON, STOP_FILE

logger = logging.getLogger(__name__)

_START_AT = re.compile(r"to start at (\S+)")
_SSH_OPTS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30")
#: OpenSSH's own exit status when the connection failed: the remote command never ran.
_SSH_FAILED = 255


class SshTransport(Protocol):
    """What ``SlurmOverSsh`` needs from a connection: run, upload, download."""

    def run(
        self, argv: Sequence[str], *, input: bytes | None = None, timeout: float = 60.0
    ) -> subprocess.CompletedProcess[bytes]: ...

    def upload_tree(self, local: Path, remote: str) -> int: ...

    def download_files(self, remote: str, rel_paths: Sequence[str], local: Path) -> None: ...

    def describe(self) -> str: ...


class OpenSshTransport:
    """The system ``ssh`` and ``rsync``, never interactive."""

    def __init__(self, host: str, *, user: str | None = None, bwlimit_mbit: int = 0) -> None:
        self.host = host
        self.user = user
        self.bwlimit_mbit = bwlimit_mbit
        self._ssh = shutil.which("ssh")
        self._rsync = shutil.which("rsync")
        if self._ssh is None:
            raise ComputeError("no ssh executable on this machine; the compute plane needs OpenSSH")

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host

    def describe(self) -> str:
        return f"ssh {self.target}"

    def run(
        self, argv: Sequence[str], *, input: bytes | None = None, timeout: float = 60.0
    ) -> subprocess.CompletedProcess[bytes]:
        command = [self._ssh, *_SSH_OPTS, self.target, "--", shlex.join(argv)]
        try:
            return subprocess.run(command, input=input, capture_output=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ComputeError(f"ssh {self.target}: {shlex.join(argv)} timed out after {timeout:g} s") from exc

    def _rsync_base(self) -> list[str]:
        if self._rsync is None:
            raise ComputeError("no rsync executable on this machine; uploads need it")
        cmd = [self._rsync, "-a", "--stats", "-e", f"{self._ssh} {' '.join(_SSH_OPTS)}"]
        if self.bwlimit_mbit > 0:
            cmd.append(f"--bwlimit={self.bwlimit_mbit * 125}")  # rsync takes KiB/s; 1 Mbit/s = 125 KB/s
        return cmd

    def upload_tree(self, local: Path, remote: str) -> int:
        self.run(["mkdir", "-p", remote], timeout=30)
        cmd = [*self._rsync_base(), f"{local}/", f"{self.target}:{remote}/"]
        done = subprocess.run(cmd, capture_output=True, timeout=3600, check=False)
        if done.returncode != 0:
            raise ComputeError(f"rsync to {self.target}:{remote} failed: {done.stderr.decode(errors='replace').strip()}")
        match = re.search(rb"Total transferred file size: ([\d,]+)", done.stdout)
        return int(match.group(1).replace(b",", b"")) if match else 0

    def download_files(self, remote: str, rel_paths: Sequence[str], local: Path) -> None:
        if not rel_paths:
            return
        local.mkdir(parents=True, exist_ok=True)
        cmd = [*self._rsync_base(), "--files-from=-", f"{self.target}:{remote}/", f"{local}/"]
        done = subprocess.run(
            cmd, input="\n".join(rel_paths).encode() + b"\n", capture_output=True, timeout=3600, check=False
        )
        if done.returncode != 0:
            raise ComputeError(f"rsync from {self.target}:{remote} failed: {done.stderr.decode(errors='replace').strip()}")


def make_transport(config: ComputeConfig) -> SshTransport:
    """The transport the config's ``transport`` names on this machine (``auto``: by OS)."""
    if config.host is None:
        raise ComputeError("a slurm-ssh cluster needs host in the compute block")
    if config.resolved_transport() == "asyncssh":
        from .login import HeldTransport

        return HeldTransport(config.host, user=config.user)
    return OpenSshTransport(config.host, user=config.user, bwlimit_mbit=config.bwlimit_mbit)


def _walltime(hours: float) -> str:
    total = max(60, round(hours * 3600))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def parse_test_only(text: str) -> datetime | None:
    """The start the scheduler estimated (its own local time), or ``None``."""
    match = _START_AT.search(text)
    if match is None:
        return None
    try:
        return datetime.fromisoformat(match.group(1)).astimezone()
    except ValueError:
        return None


#: ``sinfo`` states whose GPUs can be scheduled; a trailing flag (``mix-`` planned, ``idle~``
#: powered down, ``alloc*`` not responding) is stripped first. ``down``, ``drain``, ``drng``,
#: ``maint`` and the rest count for nothing.
_SCHEDULABLE = frozenset({"idle", "mix", "alloc", "comp", "plnd"})
_GRES = re.compile(r"gpu:([A-Za-z0-9_]+):(\d+)")


def parse_free_gpus(text: str) -> dict[str, tuple[int, int]]:
    """``{type: (free, total)}`` from ``sinfo -N -O Gres,GresUsed,StateCompact`` rows.

    ``sbatch --test-only`` on a priority partition can say "tomorrow" while a job
    started in seconds, so the menu also counts what is free
    now. A node's GPUs count only in a schedulable state; free is total minus used.
    """
    total: dict[str, int] = {}
    used: dict[str, int] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[-1].rstrip("-~*#!%$@^+") not in _SCHEDULABLE:
            continue
        for match in _GRES.finditer(fields[-3]):
            total[match.group(1)] = total.get(match.group(1), 0) + int(match.group(2))
        for match in _GRES.finditer(fields[-2]):
            used[match.group(1)] = used.get(match.group(1), 0) + int(match.group(2))
    return {kind: (max(0, n - used.get(kind, 0)), n) for kind, n in total.items()}


def render_sbatch(
    config: ComputeConfig,
    *,
    name: str,
    gpu_type: str,
    gpus: int,
    hours: float,
    output: str,
    command: str,
) -> str:
    """One job script: the site's partition, account and per-GPU resources, then the worker."""
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={name}",
        f"#SBATCH --partition={config.partition}",
    ]
    if config.account:
        lines.append(f"#SBATCH --account={config.account}")
    lines += [
        f"#SBATCH --gpus={gpu_type}:{gpus}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={config.cpus_per_gpu * gpus}",
        f"#SBATCH --mem={config.mem_per_gpu_gb * gpus}G",
        f"#SBATCH --time={_walltime(hours)}",
        f"#SBATCH --output={output}",
        "set -u",
        f"exec {command}",
        "",
    ]
    return "\n".join(lines)


class SlurmOverSsh:
    """Slurm through the transport; paths are strings with ``/`` separators."""

    def __init__(self, config: ComputeConfig, transport: SshTransport | None = None) -> None:
        if config.host is None or config.remote_root is None:
            raise ComputeError("a slurm-ssh cluster needs host and remote_root in the compute block")
        self.config = config
        self.transport = transport or make_transport(config)
        self.root = config.remote_root.rstrip("/")
        self._worker_uploaded: set[str] = set()

    # -- lifetime -----------------------------------------------------------------

    def connect(self) -> None:
        done = self.transport.run(["true"], timeout=30)
        if done.returncode != 0:
            err = done.stderr.decode(errors="replace").strip()
            hint = ""
            if "keyboard-interactive" in err or "Permission denied" in err:
                hint = (
                    f" — log in once first (`ssh {self.config.host}` in a terminal answers the Duo prompt and "
                    "leaves a multiplexed socket this transport rides)"
                )
            raise ComputeError(f"cannot reach {self.transport.describe()}: {err or 'ssh failed'}{hint}")

    def close(self) -> None:
        return None

    # -- files --------------------------------------------------------------------

    def _guard(self, remote: str) -> str:
        if not remote.startswith(self.root + "/") and remote != self.root:
            raise ComputeError(f"refusing to touch {remote}: outside the compute root {self.root}")
        return remote

    def put_tree(self, local: Path, remote: str) -> int:
        return self.transport.upload_tree(Path(local), self._guard(remote))

    def get_files(self, remote: str, patterns: Sequence[str], local: Path) -> list[str]:
        remote = self._guard(remote)
        done = self.transport.run(["find", remote, "-type", "f", "-printf", "%P\\n"], timeout=120)
        if done.returncode != 0:
            return []
        rel = [line for line in done.stdout.decode(errors="replace").splitlines() if line]
        wanted = sorted(p for p in rel if any(fnmatch.fnmatch(p, pattern) for pattern in patterns))
        self.transport.download_files(remote, wanted, Path(local))
        return wanted

    def read_text(self, remote: str) -> str | None:
        done = self.transport.run(["cat", self._guard(remote)], timeout=60)
        if done.returncode != 0:
            return None
        return done.stdout.decode("utf-8", "replace")

    def read_from(self, remote: str, offset: int) -> bytes:
        done = self.transport.run(["tail", "-c", f"+{offset + 1}", self._guard(remote)], timeout=60)
        return done.stdout if done.returncode == 0 else b""

    def write_text(self, remote: str, text: str) -> None:
        remote = self._guard(remote)
        parent = remote.rsplit("/", 1)[0]
        done = self.transport.run(
            ["sh", "-c", f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(remote)}"],
            input=text.encode("utf-8"),
            timeout=60,
        )
        if done.returncode != 0:
            raise ComputeError(f"writing {remote} failed: {done.stderr.decode(errors='replace').strip()}")

    def remove_tree(self, remote: str) -> None:
        self.transport.run(["rm", "-rf", self._guard(remote)], timeout=120)

    # -- the worker on the cluster --------------------------------------------------

    def _ensure_worker(self, session_dir: str) -> str:
        """Upload ``worker.py`` beside the session's tasks once; re-upload when it changed."""
        target = f"{session_dir}/worker.py"
        if target in self._worker_uploaded:
            return target
        source = WORKER_PATH.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        done = self.transport.run(["sha256sum", target], timeout=30)
        if done.returncode != 0 or not done.stdout.decode(errors="replace").startswith(digest):
            self.write_text(target, source.decode("utf-8"))
        self._worker_uploaded.add(target)
        return target

    def _sbatch(self, script_remote: str, script: str) -> str:
        self.write_text(script_remote, script)
        done = self.transport.run(["sbatch", "--parsable", script_remote], timeout=60)
        if done.returncode != 0:
            raise ComputeError(f"sbatch refused: {done.stderr.decode(errors='replace').strip()}")
        job_id = done.stdout.decode().strip().split(";")[0]
        if not job_id:
            raise ComputeError("sbatch returned no job id")
        return job_id

    def submit_task(self, remote_task_dir: str, *, name: str, walltime_minutes: int) -> str:
        remote_task_dir = self._guard(remote_task_dir)
        session_dir = remote_task_dir.rsplit("/tasks/", 1)[0]
        worker = self._ensure_worker(session_dir)
        script = render_sbatch(
            self.config,
            name=name,
            gpu_type=self.config.gpu_types[0],
            gpus=1,
            hours=walltime_minutes / 60.0,
            output=f"{remote_task_dir}/slurm.out",
            command=f"python3 {shlex.quote(worker)} --once {shlex.quote(remote_task_dir)}",
        )
        return self._sbatch(f"{remote_task_dir}/job.sbatch", script)

    def estimate_start(self, *, gpu_type: str, gpus: int, hours: float) -> datetime | None:
        argv = [
            "sbatch",
            "--test-only",
            f"--partition={self.config.partition}",
            *([f"--account={self.config.account}"] if self.config.account else []),
            f"--gpus={gpu_type}:{gpus}",
            f"--cpus-per-task={self.config.cpus_per_gpu * gpus}",
            f"--mem={self.config.mem_per_gpu_gb * gpus}G",
            f"--time={_walltime(hours)}",
            "--wrap",
            "true",
        ]
        done = self.transport.run(argv, timeout=60)
        return parse_test_only((done.stdout + done.stderr).decode(errors="replace"))

    def free_gpus(self) -> dict[str, tuple[int, int]]:
        """GPUs free now on the partition, per type: ``{type: (free, total)}``."""
        argv = [
            "sinfo",
            f"--partition={self.config.partition}",
            "-h",
            "-N",
            "-O",
            "NodeList:30,Gres:60,GresUsed:80,StateCompact:16",
        ]
        done = self.transport.run(argv, timeout=60)
        if done.returncode != 0:
            raise ComputeError(
                f"sinfo on {self.transport.describe()} failed: "
                f"{done.stderr.decode(errors='replace').strip() or done.returncode}"
            )
        return parse_free_gpus(done.stdout.decode(errors="replace"))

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
        session_dir = self._guard(remote_session_dir)
        worker = self._ensure_worker(session_dir)
        # A fresh lease starts from a clean slate: no stop file, and no lease.json from the
        # previous worker, which the poll would otherwise read as this lease's verdict.
        self.transport.run(
            [
                "sh",
                "-c",
                (
                    f"mkdir -p {shlex.quote(session_dir + '/tasks')} && "
                    f"rm -f {shlex.quote(session_dir + '/' + STOP_FILE)} "
                    f"{shlex.quote(session_dir + '/' + LEASE_JSON)}"
                ),
            ],
            timeout=30,
        )
        script = render_sbatch(
            self.config,
            name=name,
            gpu_type=gpu_type,
            gpus=gpus,
            hours=hours,
            output=f"{session_dir}/lease-%j.out",
            command=(
                f"python3 {shlex.quote(worker)} --serve {shlex.quote(session_dir)} "
                f"--idle-minutes {idle_minutes:g} --poll-s 2"
            ),
        )
        return self._sbatch(f"{session_dir}/lease.sbatch", script)

    def job_state(self, job_id: str) -> str:
        """The scheduler's word on a job — never a guess when the scheduler could not be asked.

        ``squeue`` answers for a job in the queue and ``sacct`` for one that has
        left it; only both saying nothing means the job is GONE. An ssh that
        never reached the cluster (exit 255: a lapsed login, a laptop off the
        network) is a ``ComputeError``, not an empty answer: read as one, a
        network drop would make every held lease read GONE and mark live
        workers lost.
        """
        done = self.transport.run(["squeue", "-j", job_id, "-h", "-o", "%T"], timeout=60)
        if done.returncode == _SSH_FAILED:
            raise ComputeError(
                f"cannot ask {self.transport.describe()} about job {job_id}: "
                f"{done.stderr.decode(errors='replace').strip() or 'ssh failed'}"
            )
        state = done.stdout.decode(errors="replace").strip().split("\n")[0].strip()
        if state:
            return state
        done = self.transport.run(["sacct", "-j", job_id, "-X", "-n", "-P", "-o", "State"], timeout=60)
        if done.returncode == _SSH_FAILED:
            raise ComputeError(
                f"cannot ask {self.transport.describe()} about job {job_id}: "
                f"{done.stderr.decode(errors='replace').strip() or 'ssh failed'}"
            )
        text = done.stdout.decode(errors="replace").strip().split("\n")[0].strip()
        return text.split()[0] if text else "GONE"

    def cancel(self, job_id: str) -> None:
        self.transport.run(["scancel", job_id], timeout=60)


__all__ = ["OpenSshTransport", "SlurmOverSsh", "SshTransport", "make_transport", "parse_free_gpus", "parse_test_only", "render_sbatch"]
