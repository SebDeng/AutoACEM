"""The lease: a held worker serving the session's queue, on the local cluster."""

from __future__ import annotations

import os
import signal
import time
from datetime import datetime
from pathlib import Path

import pytest

from autoacem.compute.local import LocalCluster
from autoacem.compute.manager import ComputeManager
from autoacem.compute.protocol import LEASE_JSON, STOP_FILE
from autoacem.errors import ComputeError
from autoacem.events import EventBus
from autoacem.session import Session
from compute_helpers import local_compute_config, store_fourd


@pytest.fixture(scope="module")
def fourd(tmp_path_factory: pytest.TempPathFactory) -> tuple[Session, str]:
    return store_fourd(tmp_path_factory.mktemp("session"))


def _until(predicate, *, timeout: float = 30.0, step: float = 0.1) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(step)
    raise AssertionError("condition not met in time")


def _manager(fourd, tmp_path: Path, *, idle_minutes: int = 45, events: EventBus | None = None) -> ComputeManager:
    session, _key = fourd
    config = local_compute_config(tmp_path).model_copy(update={"idle_minutes": idle_minutes})
    return ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config, events=events)


def test_a_lease_is_requested_becomes_active_serves_a_task_and_is_released(
    fourd: tuple[Session, str], tmp_path: Path
) -> None:
    session, key = fourd
    bus = EventBus()
    seen: list[str] = []
    bus.subscribe(lambda e: seen.append(e.kind) if e.source == "compute" else None)
    manager = _manager(fourd, tmp_path, events=bus)
    try:
        assert manager.lease().state == "none" and not manager.lease().is_held
        estimates = manager.estimate_starts()
        assert set(estimates) == {"b200", "h200"} and all(isinstance(v, datetime) for v in estimates.values())
        lease = manager.request_lease(gpu_type="h200", hours=2)
        assert lease.state == "queued" and lease.job_id and lease.gpu_type == "h200" and lease.hours == 2
        assert lease.idle_minutes == 45 and lease.estimated_start is not None
        with pytest.raises(ComputeError, match="already queued"):
            manager.request_lease()
        _until(lambda: manager.poll() is not None and manager.lease().state == "active")
        lease = manager.lease()
        assert lease.host and lease.started_at is not None and lease.ends_at is not None
        assert (lease.ends_at - lease.started_at).total_seconds() == pytest.approx(7200)
        # A task submitted under an active lease has no job of its own: the worker takes it.
        record = manager.submit("ptyrad", {"key": key, "niter": 3})
        assert record.job_id is None and record.job_state == "LEASE" and record.state == "queued"
        _until(lambda: (manager.poll(), manager.task(record.task_id).is_terminal)[1], timeout=60)
        final = manager.task(record.task_id)
        assert final.state == "imported", final.error
        assert final.host == lease.host
        _until(lambda: (manager.poll(), manager.lease().tasks_run == 1)[1])
        # Release: the worker is told, finishes what it holds, and leaves saying "stop".
        assert manager.release_lease().state == "releasing"
        _until(lambda: (manager.poll(), manager.lease().state)[1] == "released", timeout=30)
        lease = manager.lease()
        assert lease.reason == "stop" and lease.finished_at is not None and not lease.is_held
        assert manager.release_lease().state == "released"  # idempotent
        assert "lease.queued" in seen and "lease.active" in seen and "lease.releasing" in seen
        assert seen[-1] == "lease.released"
        # The record is one O(1) file beside the task folders.
        assert (session.compute_dir / LEASE_JSON).is_file()
    finally:
        manager.close()


def test_an_idle_lease_lets_the_gpu_go_on_its_own(fourd: tuple[Session, str], tmp_path: Path) -> None:
    manager = _manager(fourd, tmp_path)
    try:
        # The local cluster ignores hours; idle_minutes is what the worker honours.
        manager._config = manager._config.model_copy(update={"idle_minutes": 1})
        manager._cluster.submit_lease = _fast_idle(manager._cluster)  # type: ignore[method-assign]
        manager.request_lease(gpu_type="b200", hours=1)
        _until(lambda: (manager.poll(), manager.lease().state)[1] == "released", timeout=30)
        assert manager.lease().reason == "idle" and manager.lease().tasks_run == 0
    finally:
        manager.close()


def _fast_idle(cluster: LocalCluster):
    """The local worker with a three-second idle timeout, whatever the config says."""
    original = cluster.submit_lease

    def submit(remote_session_dir: str, **kwargs):
        kwargs["idle_minutes"] = 0.05
        return original(remote_session_dir, **kwargs)

    return submit


def test_a_lease_whose_job_dies_is_lost_and_its_waiting_tasks_with_it(
    fourd: tuple[Session, str], tmp_path: Path
) -> None:
    _session, key = fourd
    manager = _manager(fourd, tmp_path)
    try:
        lease = manager.request_lease(gpu_type="b200")
        _until(lambda: (manager.poll(), manager.lease().state)[1] == "active")
        # Hold the worker's next task back by making it busy? Simpler: kill the
        # worker outright, then submit; the task waits for a worker that is gone.
        os.kill(int(lease.job_id), signal.SIGKILL)
        manager._cluster.wait(lease.job_id, timeout=10)
        record = manager.submit("ptyrad", {"key": key, "niter": 2})  # still routed to the lease
        assert record.job_state == "LEASE"
        _until(lambda: (manager.poll(), manager.lease().state)[1] == "lost")
        assert "without the worker saying so" in (manager.lease().error or "")
        _until(lambda: (manager.poll(), manager.task(record.task_id).state)[1] == "lost")
        assert "the lease ended" in (manager.task(record.task_id).error or "")
        # A new lease can be requested once the old one is gone.
        assert manager.request_lease(gpu_type="b200").state == "queued"
        manager.release_lease()
    finally:
        manager.close()


def test_a_lease_marked_lost_comes_back_when_its_job_turns_out_alive(
    fourd: tuple[Session, str], tmp_path: Path
) -> None:
    """The ledger's verdict, not the cluster's: an outage read as GONE heals on the next poll."""
    _session, key = fourd
    manager = _manager(fourd, tmp_path)
    try:
        manager.request_lease(gpu_type="b200")
        _until(lambda: (manager.poll(), manager.lease().state)[1] == "active")
        live = manager.lease()
        manager._write_lease(
            live.model_copy(
                update={"state": "lost", "job_state": "GONE", "reason": "GONE", "error": "the lease's job ended (GONE)"}
            ),
            "lost",
        )
        assert manager.lease().state == "lost"
        manager.poll()
        restored = manager.lease()
        assert restored.state == "active" and restored.job_id == live.job_id and restored.error is None
        assert restored.job_state == "RUNNING"
        # It serves again: a task submitted now is routed to the same worker.
        record = manager.submit("ptyrad", {"key": key, "niter": 2})
        assert record.job_id is None and record.job_state == "LEASE"
        _until(lambda: (manager.poll(), manager.task(record.task_id).state)[1] == "imported", timeout=60.0)
        manager.release_lease()
        _until(lambda: (manager.poll(), manager.lease().state)[1] == "released", timeout=30)
    finally:
        manager.close()


def test_releasing_a_queued_lease_cancels_its_job(fourd: tuple[Session, str], tmp_path: Path) -> None:
    manager = _manager(fourd, tmp_path)
    try:
        lease = manager.request_lease()
        released = manager.release_lease()
        assert released.state == "released" and released.reason == "cancelled"
        manager._cluster.wait(lease.job_id, timeout=10)
        assert not (Path(manager.remote_session_dir) / STOP_FILE).exists()
    finally:
        manager.close()


def test_requests_are_validated_against_the_site(fourd: tuple[Session, str], tmp_path: Path) -> None:
    manager = _manager(fourd, tmp_path)
    try:
        with pytest.raises(ComputeError, match="acceptable set"):
            manager.request_lease(gpu_type="a5000")
        with pytest.raises(ComputeError, match="between 0 and 12"):
            manager.request_lease(hours=13)
        assert not manager.lease().is_held  # the module's session may carry an earlier, ended lease
        info = manager.describe()
        assert info["gpu_types"] == ["b200", "h200"] and info["lease"]["held"] is False
    finally:
        manager.close()


def test_cancelling_a_lease_task_writes_the_marker_the_worker_honours(
    fourd: tuple[Session, str], tmp_path: Path
) -> None:
    from autoacem.compute.protocol import CANCEL_FILE

    session, key = fourd
    config = local_compute_config(tmp_path, poll_s=0.2)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        manager.request_lease(gpu_type="h200", hours=1)
        _until(lambda: manager.poll() is not None and manager.lease().state == "active")
        record = manager.submit("ptyrad", {"key": key, "niter": 3})
        assert record.job_id is None
        cancelled = manager.cancel(record.task_id)
        assert cancelled.state == "cancelled"
        # No job to scancel: the marker in the task folder is what withdraws it.
        assert Path(record.remote_dir, CANCEL_FILE).is_file()
    finally:
        manager.close()


def test_a_previous_workers_record_is_not_taken_for_a_new_lease(tmp_path: Path) -> None:
    """After a release, lease.json says 'released' with the old job id; the next request must not read it as its own."""
    import json

    session = Session.scratch(tmp_path / "own", events=EventBus())  # its own ledger: no lease from another test
    config = local_compute_config(tmp_path, poll_s=0.2)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        first = manager.request_lease(gpu_type="h200", hours=1)
        _until(lambda: manager.poll() is not None and manager.lease().state == "active")
        manager.release_lease()
        _until(lambda: manager.poll() is not None and manager.lease().state in ("released", "expired"))
        remote = Path(manager._remote_session, LEASE_JSON)
        assert remote.is_file() and json.loads(remote.read_text())["state"] == "released"
        second = manager.request_lease(gpu_type="h200", hours=1)
        assert second.job_id != first.job_id and second.state == "queued"
        # The poll right after the request finds no verdict for the new lease: it stays queued or goes active.
        manager.poll()
        assert manager.lease().state in ("queued", "active"), manager.lease().state
        _until(lambda: manager.poll() is not None and manager.lease().state == "active")
        assert manager.lease().job_id == second.job_id
    finally:
        manager.close()


def test_a_task_submitted_right_after_the_lease_starts_goes_to_the_lease(
    fourd: tuple[Session, str], tmp_path: Path
) -> None:
    """The ledger may still say queued when the worker is already up: submit looks once before routing."""
    from compute_helpers import store_fourd

    session, key = store_fourd(tmp_path / "own")  # its own ledger and worker, not the module's
    config = local_compute_config(tmp_path, poll_s=0.2)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        manager.request_lease(gpu_type="h200", hours=1)
        assert manager.lease().state == "queued"
        # Wait for the worker to be up WITHOUT polling the manager, then submit.
        _until(lambda: (Path(manager._remote_session) / LEASE_JSON).is_file())
        time.sleep(0.5)
        record = manager.submit("ptyrad", {"key": key, "niter": 3})
        assert record.job_id is None and record.job_state == "LEASE", (record.job_id, record.job_state)
        assert manager.lease().state == "active"
    finally:
        manager.close()
