"""A dataset already on the cluster: only the parameter file is staged, the raw stays where it lies."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import yaml

from autoacem.compute.config import ComputeConfig, KindConfig
from autoacem.compute.local import LocalCluster
from autoacem.compute.manager import ComputeManager
from autoacem.data.empad_export import dump_ptyrad_params, ptyrad_params
from autoacem.errors import ComputeError
from autoacem.events import EventBus
from autoacem.session import Session
from compute_helpers import FAKE_PTYRAD, PY


def _params(path: Path, *, raw: str, niter: int = 30) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_ptyrad_params(
        path,
        ptyrad_params(
            raw_path=raw,
            scan_shape=(4, 4),
            ht_v=300e3,
            aperture_rad=21.4e-3,
            angular_pixel_rad=0.718e-3,
            c1_m=40e-9,
            scan_step_m=2.47e-10,
            mirror=True,
            output_dir="/nfs/somewhere/output/",
            prefix="set_a_full",
            probe_modes=4,
            niter=niter,
            save_iters=50,
        ),
    )
    return path


def _config(tmp_path: Path) -> ComputeConfig:
    fake = tmp_path / "fake_ptyrad.py"
    fake.write_text(FAKE_PTYRAD)
    command = f'"{PY}" "{fake.as_posix()}" {{params}}'
    return ComputeConfig(
        kind="local",
        remote_root=str(tmp_path / "cluster"),
        poll_s=0.2,
        kinds={"ptyrad-remote": KindConfig(command=command, walltime_minutes=5)},
    )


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


def test_only_the_parameter_file_travels_and_the_raw_path_is_the_clusters(tmp_path: Path) -> None:
    yaml_path = _params(tmp_path / "params" / "set_a" / "ptyrad_params_full.yaml", raw="/nfs/scratch/set_a/scan_x256_y256.raw")
    session = Session.scratch(tmp_path / "session", events=EventBus())
    config = _config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        record = manager.submit("ptyrad-remote", {"params": str(yaml_path)})
        assert record.kind == "ptyrad-remote" and record.state == "queued"
        assert record.progress.niter == 30
        staged = manager.local_task_dir(record.task_id) / "input" / "dataset"
        assert sorted(p.name for p in staged.iterdir()) == ["ptyrad_params_full.yaml"]  # no raw copied
        doc = yaml.safe_load((staged / "ptyrad_params_full.yaml").read_text())
        assert doc["init_params"]["meas_params"]["path"] == "/nfs/scratch/set_a/scan_x256_y256.raw"
        assert doc["recon_params"]["output_dir"] == f"{record.remote_dir}/output/"
        assert doc["init_params"]["probe_aberrations"]["C10"] == pytest.approx(400.0)
        assert doc["recon_params"]["NITER"] == 30 and doc["recon_params"]["SAVE_ITERS"] == 30
        assert record.script[-1].endswith("ptyrad_params_full.yaml")
        final = _wait(manager, record.task_id)
        assert final.state == "imported", final.error
        frames = session.datastore.read_frames(final.result["series_key"])
        # Attributed to the dataset's folder on the cluster, the way a folder task is to its folder.
        assert frames[0].metadata.extra["source_key"] == "set_a"
    finally:
        manager.close()


def test_raw_override_niter_override_and_a_relative_raw_are_handled(tmp_path: Path) -> None:
    yaml_path = _params(tmp_path / "params" / "ptyrad_params.yaml", raw="scan_x256_y256.raw", niter=600)
    session = Session.scratch(tmp_path / "session", events=EventBus())
    config = _config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        # A relative raw in the file and no override: refused before anything is staged.
        with pytest.raises(ComputeError, match="absolute path"):
            manager.submit("ptyrad-remote", {"params": str(yaml_path)})
        record = manager.submit(
            "ptyrad-remote",
            {"params": str(yaml_path), "raw": "/nfs/scratch/set_b/scan_x256_y256.raw", "niter": 40},
        )
        assert record.progress.niter == 40
        doc = yaml.safe_load((manager.local_task_dir(record.task_id) / "input" / "dataset" / "ptyrad_params.yaml").read_text())
        assert doc["init_params"]["meas_params"]["path"] == "/nfs/scratch/set_b/scan_x256_y256.raw"
        assert doc["recon_params"]["NITER"] == 40 and doc["recon_params"]["SAVE_ITERS"] == 40
        final = _wait(manager, record.task_id)
        assert final.state == "imported", final.error
        assert session.datastore.read_frames(final.result["series_key"])[0].metadata.extra["source_key"] == "set_b"
        with pytest.raises(ComputeError, match="not a parameter file"):
            manager.submit("ptyrad-remote", {"params": str(tmp_path / "missing.yaml")})
    finally:
        manager.close()


def test_a_poll_without_collection_leaves_a_finished_task_in_flight(tmp_path: Path) -> None:
    """A submitter asking which leases are active must not wait behind a download."""
    yaml_path = _params(tmp_path / "params" / "d1" / "p.yaml", raw="/nfs/scratch/d1/scan_x256_y256.raw", niter=5)
    session = Session.scratch(tmp_path / "session", events=EventBus())
    config = _config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        record = manager.submit("ptyrad-remote", {"params": str(yaml_path)})
        deadline = time.time() + 30
        while time.time() < deadline:
            manager.poll(collect=False)
            current = manager.task(record.task_id)
            assert current is not None and not current.is_terminal  # never imported by a no-collect poll
            if current.state == "running" and current.progress.iteration == 5:
                break
            time.sleep(0.2)
        # The fake run has long finished; one collecting poll imports it.
        final = _wait(manager, record.task_id)
        assert final.state == "imported", final.error
    finally:
        manager.close()
