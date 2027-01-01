"""A dataset folder on disk goes to the cluster as it is, with its parameter file pointed at the task."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from autoacem.compute.config import ComputeConfig, KindConfig
from autoacem.compute.local import LocalCluster
from autoacem.compute.manager import ComputeManager
from autoacem.data.empad_export import dump_ptyrad_params, ptyrad_params, write_empad_raw
from autoacem.errors import ComputeError
from autoacem.events import EventBus
from autoacem.session import Session
from compute_helpers import FAKE_PTYRAD, PY


def _folder(root: Path, *, niter: int = 30, raw_name: str = "scan_x4_y4.raw") -> Path:
    """An EMPAD-style dataset folder: the raw, a sidecar, and a parameter file naming a cluster path."""
    folder = root / "real_set"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    write_empad_raw(folder / raw_name, (rng.random((128, 128)).astype(np.float32) for _ in range(16)))
    (folder / "real_set.xml").write_text("<root/>")
    dump_ptyrad_params(
        folder / "ptyrad_params.yaml",
        ptyrad_params(
            raw_path=f"/nfs/somewhere/data/real_set/{raw_name}",
            scan_shape=(4, 4),
            ht_v=300e3,
            aperture_rad=30e-3,
            angular_pixel_rad=1.689e-3,
            c1_m=7e-9,
            scan_step_m=0.35e-10,
            mirror=True,
            output_dir="/nfs/somewhere/data/real_set/output/",
            prefix="real_set",
            probe_modes=4,
            niter=niter,
            save_iters=50,
        ),
    )
    return folder


def _config(tmp_path: Path) -> ComputeConfig:
    fake = tmp_path / "fake_ptyrad.py"
    fake.write_text(FAKE_PTYRAD)
    command = f'"{PY}" "{fake.as_posix()}" {{params}}'
    return ComputeConfig(
        kind="local",
        remote_root=str(tmp_path / "cluster"),
        poll_s=0.2,
        kinds={
            "ptyrad": KindConfig(command=command, walltime_minutes=5),
            "ptyrad-folder": KindConfig(command=command, walltime_minutes=5),
        },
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


def test_a_folder_goes_out_as_it_is_and_its_parameter_file_points_at_the_task(tmp_path: Path) -> None:
    folder = _folder(tmp_path / "data")
    session = Session.scratch(tmp_path / "session", events=EventBus())
    config = _config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        record = manager.submit("ptyrad-folder", {"folder": str(folder)})
        assert record.kind == "ptyrad-folder" and record.state == "queued"
        # NITER read off the file for the progress bar; the raw and the sidecar copied byte for byte.
        assert record.progress.niter == 30
        staged = manager.local_task_dir(record.task_id) / "input" / "dataset"
        assert (staged / "scan_x4_y4.raw").read_bytes() == (folder / "scan_x4_y4.raw").read_bytes()
        assert (staged / "real_set.xml").is_file()
        doc = yaml.safe_load((staged / "ptyrad_params.yaml").read_text())
        assert doc["init_params"]["meas_params"]["path"] == f"{record.remote_dir}/input/dataset/scan_x4_y4.raw"
        assert doc["recon_params"]["output_dir"] == f"{record.remote_dir}/output/"
        # The operator's numbers are untouched; SAVE_ITERS became a divisor of NITER (30, not 50).
        assert doc["init_params"]["probe_aberrations"]["C10"] == pytest.approx(70.0)
        assert doc["init_params"]["meas_calibration"]["value"] == pytest.approx(17.76)
        assert doc["recon_params"]["NITER"] == 30 and doc["recon_params"]["SAVE_ITERS"] == 30
        assert record.script[-1].endswith("ptyrad_params.yaml")
        final = _wait(manager, record.task_id)
        assert final.state == "imported", final.error
        assert final.result is not None and final.result["niter"] == 30
        frames = session.datastore.read_frames(final.result["series_key"])
        assert frames[0].metadata.detector == "ptyrad-phase"
        assert frames[0].metadata.extra["source_key"] == "real_set"
        assert session.datastore.file_attrs(final.result["series_key"])["source_key"] == "real_set"
        assert json.loads((manager.local_task_dir(record.task_id) / "record.json").read_text())["kind"] == "ptyrad-folder"
    finally:
        manager.close()


def test_niter_can_be_overridden_and_a_folder_without_its_raw_is_refused(tmp_path: Path) -> None:
    folder = _folder(tmp_path / "data", niter=600)
    session = Session.scratch(tmp_path / "session", events=EventBus())
    config = _config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        record = manager.submit("ptyrad-folder", {"folder": str(folder), "niter": 8})
        staged = manager.local_task_dir(record.task_id) / "input" / "dataset"
        doc = yaml.safe_load((staged / "ptyrad_params.yaml").read_text())
        assert doc["recon_params"]["NITER"] == 8 and doc["recon_params"]["SAVE_ITERS"] == 8
        assert record.progress.niter == 8
        (folder / "scan_x4_y4.raw").unlink()
        with pytest.raises(ComputeError, match="not a file"):
            manager.submit("ptyrad-folder", {"folder": str(folder)})
        with pytest.raises(ComputeError, match="not a folder"):
            manager.submit("ptyrad-folder", {"folder": str(tmp_path / "nowhere")})
        with pytest.raises(ComputeError, match="parameter file"):
            manager.submit("ptyrad-folder", {"folder": str(folder), "params": "missing.yaml"})
    finally:
        manager.close()


def test_collection_pins_model_globs_to_the_final_iteration() -> None:
    """Intermediate saves of a multislice model are gigabytes each; only the final one comes home."""
    from autoacem.compute.manager import final_only

    patterns = ["*model_iter*.hdf5", "*ptyrad_log.txt", "*.log"]
    assert final_only(patterns, 120) == ["*model_iter0120.hdf5", "*ptyrad_log.txt", "*.log"]
    assert final_only(patterns, None) == patterns
    assert final_only(["*model_iter*.hdf5"], 30) == ["*model_iter0030.hdf5"]
