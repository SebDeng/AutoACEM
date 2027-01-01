"""The compute manager on the local cluster: a twin 4D set out, a reconstruction back.

Twin-only, no network: ``LocalCluster`` runs the real worker as a subprocess and
a fake PtyRAD (``fake_ptyrad.py``, written here) reads the parameter file the
exporter wrote, prints PtyRAD's own progress lines and writes a
``model_iter*.hdf5`` in the layout ``tests/test_empad_export.py`` pins.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from autoacem.compute.config import ComputeConfig
from autoacem.compute.local import LocalCluster
from autoacem.compute.manager import RECORD_JSON, ComputeManager
from autoacem.compute.protocol import DONE_JSON, LOG_NAME, RESULT_JSON, TASK_JSON
from autoacem.errors import ComputeError
from autoacem.events import EventBus
from autoacem.session import Session
from compute_helpers import local_compute_config, store_fourd


@pytest.fixture(scope="module")
def fourd_session(tmp_path_factory: pytest.TempPathFactory) -> Session:
    """A scratch session holding one 4x4 twin 4D set (built once: the S-matrix is the cost)."""
    session, key = store_fourd(tmp_path_factory.mktemp("session"))
    session.fourd_key = key  # type: ignore[attr-defined]
    return session


_config = local_compute_config


def _wait(manager: ComputeManager, task_id: str, *, timeout: float = 60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        manager.poll()
        record = manager.task(task_id)
        assert record is not None
        if record.is_terminal:
            return record
        time.sleep(0.2)
    raise AssertionError(f"task {task_id} did not finish: {manager.task(task_id)}")


def test_a_ptyrad_task_goes_out_as_an_export_and_comes_back_as_a_series(
    fourd_session: Session, tmp_path: Path
) -> None:
    bus = EventBus()
    seen: list = []
    bus.subscribe(lambda event: seen.append(event))
    config = _config(tmp_path)
    manager = ComputeManager(session=fourd_session, cluster=LocalCluster(config.local_root()), config=config, events=bus)
    try:
        record = manager.submit("ptyrad", {"key": fourd_session.fourd_key, "niter": 5, "probe_modes": 2})
        assert record.state == "queued" and record.job_id and record.kind == "ptyrad"
        assert record.progress.niter == 5 and record.progress.iteration is None
        # The staged input is the exporter's dataset, and the script names it where the worker sees it.
        local = manager.local_task_dir(record.task_id)
        assert (local / "input" / "dataset" / "ptyrad_params.yaml").is_file()
        params = json.loads(json.dumps(__import__("yaml").safe_load((local / "input" / "dataset" / "ptyrad_params.yaml").read_text())))
        assert params["init_params"]["meas_params"]["path"].startswith(record.remote_dir)
        assert params["recon_params"]["output_dir"] == f"{record.remote_dir}/output/"
        assert record.script[-1].endswith("ptyrad_params.yaml")
        assert Path(record.remote_dir, TASK_JSON).is_file()  # the worker's copy
        final = _wait(manager, record.task_id)
        assert final.state == "imported", final.error
        assert final.progress.iteration == 5 and final.progress.loss == pytest.approx(0.2)
        assert final.progress.fraction == 1.0 and final.exit_code == 0 and final.host
        assert final.result is not None and final.result["niter"] == 5
        # The reconstruction is a series of the session, attributed to its source.
        key = final.result["series_key"]
        frames = fourd_session.datastore.read_frames(key)
        assert len(frames) == 2 and frames[0].metadata.detector == "ptyrad-phase"
        assert frames[0].data.shape == (16, 16) and frames[0].metadata.pixel_size_m == pytest.approx(0.25e-10)
        assert frames[0].metadata.extra["source_key"] == fourd_session.fourd_key
        attrs = fourd_session.datastore.file_attrs(key)
        assert attrs["task_id"] == record.task_id and attrs["source_key"] == fourd_session.fourd_key
        # The ledger: one folder per task, the log copied, the result written, no index anywhere.
        assert (local / RECORD_JSON).is_file() and (local / RESULT_JSON).is_file()
        assert "Iter: 5, Total Loss: 0.2000" in (local / LOG_NAME).read_text()
        assert list((local / "output").rglob("model_iter0005.hdf5"))
        assert not any(p.name.endswith(("index.json", "tasks.json")) for p in fourd_session.compute_dir.rglob("*"))
        kinds = [e.kind for e in seen if e.source == "compute"]
        assert kinds[:2] == ["task.staged", "task.queued"]
        assert "task.running" in kinds and "task.progress" in kinds and kinds[-1] == "task.imported"
        assert manager.tasks()[0].task_id == record.task_id
        assert manager.describe()["kinds"] == ["ptyrad"]
    finally:
        manager.close()


def test_a_failing_reconstruction_is_a_failed_task_quoting_its_log(
    fourd_session: Session, tmp_path: Path
) -> None:
    config = _config(tmp_path, fail=True)
    manager = ComputeManager(session=fourd_session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        record = manager.submit("ptyrad", {"key": fourd_session.fourd_key, "niter": 3})
        final = _wait(manager, record.task_id)
        assert final.state == "failed" and final.exit_code == 7
        assert final.error is not None and final.error.startswith("exit code 7") and "Iter: 1" in final.error
        assert final.result is None
    finally:
        manager.close()


def test_a_kind_without_a_site_command_is_refused_by_name(fourd_session: Session, tmp_path: Path) -> None:
    config = ComputeConfig(kind="local", remote_root=str(tmp_path / "cluster"))
    manager = ComputeManager(session=fourd_session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        assert manager.kinds() == {}
        with pytest.raises(ComputeError, match="no command in this site's compute.kinds"):
            manager.submit("ptyrad", {"key": fourd_session.fourd_key})
        with pytest.raises(ComputeError, match="unknown compute kind"):
            manager.submit("no-such-kind", {})
        with pytest.raises(ComputeError, match="parameters"):
            config2 = _config(tmp_path)
            ComputeManager(session=fourd_session, cluster=LocalCluster(config2.local_root()), config=config2).submit(
                "ptyrad", {"key": fourd_session.fourd_key, "niter": 0}
            )
    finally:
        manager.close()


def test_a_job_that_vanishes_without_a_done_record_is_lost_not_hidden(
    fourd_session: Session, tmp_path: Path
) -> None:
    config = _config(tmp_path)
    cluster = LocalCluster(config.local_root())
    manager = ComputeManager(session=fourd_session, cluster=cluster, config=config)
    try:
        record = manager.submit("ptyrad", {"key": fourd_session.fourd_key, "niter": 200})
        cluster.cancel(record.job_id)  # the node died, from the manager's point of view
        cluster.wait(record.job_id, timeout=10)
        # The worker never wrote done.json: the process was terminated mid-run.
        assert not Path(record.remote_dir, DONE_JSON).exists()
        final = _wait(manager, record.task_id)
        assert final.state == "lost" and "without writing a done record" in (final.error or "")
    finally:
        manager.close()


def test_cancel_marks_the_task_and_ends_its_job(fourd_session: Session, tmp_path: Path) -> None:
    config = _config(tmp_path)
    manager = ComputeManager(session=fourd_session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        record = manager.submit("ptyrad", {"key": fourd_session.fourd_key, "niter": 500})
        cancelled = manager.cancel(record.task_id)
        assert cancelled.state == "cancelled" and cancelled.is_terminal
        assert manager.cancel(record.task_id).state == "cancelled"  # idempotent
        assert manager.poll() == []  # a terminal task is not polled again
    finally:
        manager.close()


def test_the_polling_thread_finishes_a_task_on_its_own(fourd_session: Session, tmp_path: Path) -> None:
    config = _config(tmp_path)
    manager = ComputeManager(session=fourd_session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        manager.start()
        record = manager.submit("ptyrad", {"key": fourd_session.fourd_key, "niter": 2})
        deadline = time.time() + 60
        while time.time() < deadline and not manager.task(record.task_id).is_terminal:
            time.sleep(0.2)
        assert manager.task(record.task_id).state == "imported"
        data, offset = manager.log_tail(record.task_id)
        assert b"Iter: 2" in data and offset == len(data)
    finally:
        manager.close()
