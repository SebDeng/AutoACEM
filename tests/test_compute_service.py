"""The compute routes: submit by kind, watch by task, collect as a series — loopback only."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.service import create_app
from compute_helpers import local_compute_config, store_fourd, wave_config


@pytest.fixture(scope="module")
def fourd_root(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("root")
    session, key = store_fourd(root)
    session.close()
    return root, key


def test_a_site_without_a_compute_block_says_so(tmp_path: Path) -> None:
    config = SiteConfig(name="t", backend=TwinBackendConfig(seed=1), data=DataConfig(root=tmp_path))
    with TestClient(create_app(config)) as client:
        state = client.get("/api/compute").json()
        assert state == {"configured": False, "error": None, "lease": None, "tasks": [], "kinds": []}
        assert client.post("/api/compute/tasks", json={"kind": "ptyrad", "params": {}}).status_code == 409


def test_a_task_submitted_by_kind_is_watched_and_lands_as_a_series(
    fourd_root: tuple[Path, str], tmp_path: Path
) -> None:
    root, key = fourd_root
    config = SiteConfig(
        name="t",
        backend=wave_config(),
        data=DataConfig(root=root),
        compute=local_compute_config(tmp_path),
    )
    with TestClient(create_app(config)) as client:
        state = client.get("/api/compute").json()
        assert state["configured"] is True and state["kinds"] == ["ptyrad"] and state["tasks"] == []
        bad = client.post("/api/compute/tasks", json={"kind": "ptyrad", "params": {"key": key, "niter": 0}})
        assert bad.status_code == 400 and "parameters" in bad.json()["detail"]
        accepted = client.post("/api/compute/tasks", json={"kind": "ptyrad", "params": {"key": key, "niter": 4}})
        assert accepted.status_code == 202
        task = accepted.json()
        assert task["state"] == "queued" and task["kind"] == "ptyrad" and "script" not in task
        task_id = task["task_id"]
        deadline = time.time() + 60
        while time.time() < deadline:
            task = client.get(f"/api/compute/tasks/{task_id}").json()
            if task["state"] in ("imported", "failed", "lost"):
                break
            time.sleep(0.2)
        assert task["state"] == "imported", task.get("error")
        assert task["fraction"] == 1.0 and task["progress"]["iteration"] == 4
        series_key = task["result"]["series_key"]
        assert series_key in client.get("/api/data").json()["keys"]
        assert client.get(f"/api/data/{series_key}").json()["frames"] == 2
        log = client.get(f"/api/compute/tasks/{task_id}/log").json()
        assert "Iter: 4" in log["log"] and log["next"] > 0
        assert client.get(f"/api/compute/tasks/{task_id}/log", params={"offset": log["next"]}).json()["log"] == ""
        assert client.get("/api/compute").json()["tasks"][0]["task_id"] == task_id
        assert client.get("/api/compute/tasks/nope").status_code == 404
        assert client.post("/api/compute/tasks/nope/cancel").status_code == 404
        assert client.post(f"/api/compute/tasks/{task_id}/cancel").json()["state"] == "imported"


def test_the_lease_routes_request_watch_and_release(fourd_root: tuple[Path, str], tmp_path: Path) -> None:
    root, key = fourd_root
    config = SiteConfig(
        name="t",
        backend=wave_config(),
        data=DataConfig(root=root),
        compute=local_compute_config(tmp_path),
    )
    with TestClient(create_app(config)) as client:
        assert client.get("/api/compute/lease").json()["state"] == "none"
        estimates = client.get("/api/compute/lease/estimates", params={"hours": 2}).json()
        assert estimates["hours"] == 2 and set(estimates["estimates"]) == {"b200", "h200"}
        assert client.post("/api/compute/lease", json={"gpu_type": "a5000"}).status_code == 409
        accepted = client.post("/api/compute/lease", json={"gpu_type": "b200", "hours": 1})
        assert accepted.status_code == 202 and accepted.json()["state"] == "queued"
        assert client.post("/api/compute/lease", json={}).status_code == 409  # one at a time
        deadline = time.time() + 30
        while time.time() < deadline and client.get("/api/compute/lease").json()["state"] != "active":
            time.sleep(0.2)
        lease = client.get("/api/compute/lease").json()
        assert lease["state"] == "active" and lease["held"] is True and lease["host"]
        task = client.post("/api/compute/tasks", json={"kind": "ptyrad", "params": {"key": key, "niter": 2}}).json()
        assert task["job_id"] is None and task["job_state"] == "LEASE"
        deadline = time.time() + 60
        while time.time() < deadline:
            task = client.get(f"/api/compute/tasks/{task['task_id']}").json()
            if task["state"] in ("imported", "failed", "lost"):
                break
            time.sleep(0.2)
        assert task["state"] == "imported", task.get("error")
        assert client.delete("/api/compute/lease").json()["state"] == "releasing"
        deadline = time.time() + 30
        while time.time() < deadline and client.get("/api/compute/lease").json()["held"]:
            time.sleep(0.2)
        lease = client.get("/api/compute/lease").json()
        assert lease["state"] == "released" and lease["reason"] == "stop" and lease["tasks_run"] == 1
        assert client.get("/api/compute").json()["lease"]["state"] == "released"
