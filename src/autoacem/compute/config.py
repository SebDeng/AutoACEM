"""The ``compute:`` block of a site config: where a session's GPU work runs.

Every value here is a site fact or an operator-visible default: the cluster's
host, the account, the partition, the environment a kind runs in. None of it is
a constant in code. The block lives in ``configs/local/`` for a real cluster::

    compute:
      host: cluster.example.org
      user: me
      remote_root: /scratch/me/autoacem
      partition: gpu
      account: my-allocation
      gpu_types: [h100, a100]

The checked-in configs carry none, and the test suite uses ``kind: local``, a
cluster that runs the same worker as a subprocess.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Many clusters cancel a job whose GPU has been idle for about two hours. A
#: worker that releases itself inside that window never has to be cancelled; a
#: config that asks for more is a human asserting that the cluster agreed to it.
IDLE_CEILING_MINUTES = 110

#: The answers Duo's prompt takes that are not a secret: an option's number
#: (``1`` is a push to the first device), or the words ``push`` and ``phone``.
#: A six-digit passcode is single-use and does not match.
DUO_ANSWER = re.compile(r"push|phone|[1-9]")


class KindConfig(BaseModel):
    """How one task kind runs on this cluster: the environment and the command.

    ``setup`` are shell lines run before ``command`` (``module load …``,
    ``conda activate …``). ``command`` is a template; the placeholders are
    ``{params}`` (the kind's parameter file on the cluster), ``{input}`` and
    ``{output}`` (the task's folders), ``{gpu}`` (the GPU index the worker
    pinned the task to) and ``{n}`` (a per-task integer).
    """

    model_config = ConfigDict(frozen=True)

    setup: tuple[str, ...] = ()
    command: str
    #: The ``--time`` a batch-mode job asks for; a lease has its own walltime.
    walltime_minutes: int = Field(default=90, ge=1)
    #: A regex with named groups (``iteration``, ``niter``, ``loss``) the
    #: worker applies to every log line to report progress. ``None`` reports
    #: none.
    progress_regex: str | None = None


class ComputeConfig(BaseModel):
    """The compute plane's site facts."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["slurm-ssh", "local"] = "slurm-ssh"
    #: The login node. ``slurm-ssh`` only. An alias in the operator's
    #: ``~/.ssh/config`` works with either transport.
    host: str | None = None
    #: How the plane reaches the login node. ``openssh``: the system
    #: ``ssh``/``rsync``, riding the operator's ControlMaster socket (macOS,
    #: Linux). ``asyncssh``: the login ``autoacem compute login`` holds, for
    #: Windows, whose OpenSSH has no ControlMaster (``login.py``). ``auto`` is
    #: ``asyncssh`` on Windows and ``openssh`` elsewhere.
    transport: Literal["auto", "openssh", "asyncssh"] = "auto"
    #: What ``autoacem compute login`` answers a Duo prompt without asking:
    #: ``1`` (or ``push``) sends a push to the first device Duo lists, so the
    #: operator only taps the phone. ``None`` asks on the terminal. Never a
    #: passcode, and a password prompt is never answered.
    duo_answer: str | None = None
    #: How long ``autoacem compute login`` holds the connection.
    login_hours: float = Field(default=12.0, gt=0.0)
    #: A transfer node for bulk data, at the cost of a second connection and
    #: a second Duo. ``None`` sends everything over the login connection.
    transfer_host: str | None = None
    #: The account the operator logs in as: their own, never the platform's.
    user: str | None = None
    #: Where sessions' queues and tasks live on the cluster (``slurm-ssh``),
    #: or on this machine (``local``; ``None`` is a temporary directory).
    remote_root: str | None = None
    #: The AutoACEM checkout on the cluster, for kinds that run it.
    checkout: str | None = None
    partition: str = "gpu"
    #: ``sbatch --account``; ``None`` submits under the default association.
    account: str | None = None
    #: Preference order; the request is ``--gpus=<type>:<n>``.
    gpu_types: tuple[str, ...] = ("b200", "h200")
    gpus: int = Field(default=1, ge=1)
    cpus_per_gpu: int = Field(default=8, ge=1)
    mem_per_gpu_gb: int = Field(default=96, ge=1)
    default_lease_hours: float = Field(default=4.0, gt=0.0)
    max_lease_hours: float = Field(default=12.0, gt=0.0)
    #: The worker exits after this long without a task; the cluster need not
    #: cancel anything.
    idle_minutes: int = Field(default=45, ge=1)
    #: A human's assertion that the cluster agreed to a hold past its idle-GPU
    #: rule. Nothing in the code can set it.
    idle_rule_exemption: bool = False
    #: The service's loopback port on the compute node.
    rpc_port: int = Field(default=8765, ge=1, le=65535)
    #: How often the manager reads job state and task status. Bounded, never
    #: a spin.
    poll_s: float = Field(default=15.0, gt=0.0)
    #: Upload cap; 0 is uncapped. Set once the site's link is measured.
    bwlimit_mbit: int = Field(default=0, ge=0)
    kinds: dict[str, KindConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> ComputeConfig:
        if self.kind == "slurm-ssh":
            missing = [name for name in ("host", "user", "remote_root") if getattr(self, name) is None]
            if missing:
                raise ValueError(f"compute kind slurm-ssh needs {', '.join(missing)}")
        if self.idle_minutes > IDLE_CEILING_MINUTES and not self.idle_rule_exemption:
            raise ValueError(
                f"idle_minutes={self.idle_minutes} is past the {IDLE_CEILING_MINUTES}-minute "
                "ceiling that a cluster's idle-GPU rule allows; set idle_rule_exemption: true only "
                "once the cluster has agreed to a longer hold in writing"
            )
        if self.max_lease_hours < self.default_lease_hours:
            raise ValueError("max_lease_hours must be at least default_lease_hours")
        if self.duo_answer is not None and not DUO_ANSWER.fullmatch(self.duo_answer):
            raise ValueError(
                f"duo_answer={self.duo_answer!r} is not a Duo option: write 1 (or push) for a push, "
                "a phone option's number, or leave it out to answer on the terminal; a passcode "
                "is single-use and never belongs in a config"
            )
        return self

    def resolved_transport(self) -> Literal["openssh", "asyncssh"]:
        """The transport ``auto`` means on this machine."""
        if self.transport != "auto":
            return self.transport
        return "asyncssh" if os.name == "nt" else "openssh"

    def local_root(self) -> Path | None:
        """The ``local`` cluster's directory, or ``None`` for a temporary one."""
        return None if self.remote_root is None else Path(self.remote_root).expanduser()


__all__ = ["DUO_ANSWER", "IDLE_CEILING_MINUTES", "ComputeConfig", "KindConfig"]
