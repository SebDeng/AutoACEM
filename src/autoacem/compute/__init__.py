"""The compute plane: a session's GPU work on an HPC cluster.

Kept import-light: ``autoacem.config`` imports ``compute.config`` for the
``compute:`` block, so nothing here may import the site config at module
level. ``create_manager`` is the one construction point the service, the CLI
and the console use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import ComputeConfig, KindConfig

if TYPE_CHECKING:
    from ..events import EventBus
    from ..session import Session
    from .manager import ComputeManager


def create_manager(config: ComputeConfig, session: Session, events: EventBus | None = None) -> ComputeManager:
    """A manager over the cluster the config names. Raises ``ComputeError`` for a kind not built yet."""
    from ..errors import ComputeError
    from .manager import ComputeManager

    if config.kind == "local":
        from .local import LocalCluster

        cluster = LocalCluster(config.local_root())
        return ComputeManager(session=session, cluster=cluster, config=config, events=events)
    if config.kind == "slurm-ssh":
        from .slurm import SlurmOverSsh

        cluster = SlurmOverSsh(config)
        cluster.connect()  # a lapsed login is a sentence here, not a failed submit later
        return ComputeManager(session=session, cluster=cluster, config=config, events=events)
    raise ComputeError(f"unknown compute kind {config.kind!r}")


__all__ = ["ComputeConfig", "KindConfig", "create_manager"]
