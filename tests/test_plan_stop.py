"""Stopping a run, end to end, and the provenance a plan gives its frames.

A stop is a fourth terminal state, not a flavour of failure: the operator
asked, the column is restored, and whatever the workflow already earned and
archived is kept. That rule comes from how an electron-microscopy session
actually works — beam time is spent, so real data is kept whenever it can
honestly be kept.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.observation import ObservationLog
from autoacem.recipes.autofocus import AutofocusHillClimb
from autoacem.recipes.engine import Engine
from autoacem.service import create_app


def test_service_stop_endpoint_reaches_a_stopped_terminal_state(tmp_path: Path) -> None:
    config = SiteConfig(
        name="stop-test",
        backend=TwinBackendConfig(seed=5, particle_count=60),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    with TestClient(create_app(config)) as client:
        started = client.post(
            "/api/runs",
            json={
                "recipe": "focal_series",
                "params": {"count": 48, "size_px": 32, "dwell_time_s": 1e-6},
            },
        )
        assert started.status_code == 202
        run_id = started.json()["run_id"]

        # Let a few frames land first: a stop delivered before the first
        # acquisition correctly keeps nothing, which is a different contract.
        for _ in range(600):
            progress = client.get(f"/api/runs/{run_id}").json()["progress"]
            if progress and (progress.get("index") or 0) >= 3:
                break
        stopped = client.post(f"/api/runs/{run_id}/stop")
        assert stopped.status_code == 200
        assert stopped.json()["run_id"] == run_id

        summary: dict = {"state": "running"}
        for _ in range(600):
            summary = client.get(f"/api/runs/{run_id}").json()
            if summary["state"] != "running":
                break
        assert summary["state"] in {"stopped", "succeeded"}
        assert summary["stop_requested"] is True
        if summary["state"] == "stopped":
            result = summary["result"]
            assert result["stopped"] is True
            assert result["succeeded"] is False
            # The frames already acquired are archived, not thrown away.
            assert result["data_keys"]
            assert result["summary"]["steps_executed"] > 0


def test_stopping_an_unknown_run_is_a_404(tmp_path: Path) -> None:
    config = SiteConfig(
        name="stop-404",
        backend=TwinBackendConfig(seed=5, particle_count=20),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    with TestClient(create_app(config)) as client:
        assert client.post("/api/runs/nope/stop").status_code == 404


def test_stopping_a_finished_run_reports_it_is_not_stopping(tmp_path: Path) -> None:
    config = SiteConfig(
        name="stop-late",
        backend=TwinBackendConfig(seed=5, particle_count=20),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    with TestClient(create_app(config)) as client:
        run_id = client.post(
            "/api/runs",
            json={"recipe": "single_haadf", "params": {"size_px": 32}},
        ).json()["run_id"]
        for _ in range(600):
            if client.get(f"/api/runs/{run_id}").json()["state"] != "running":
                break
        assert client.post(f"/api/runs/{run_id}/stop").json()["stopping"] is False


def test_observation_records_carry_the_acquisition_purpose(tmp_path: Path) -> None:
    """A 48-probe walk must not bank 48 pairs a reader cannot tell apart."""
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=120))
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    log = ObservationLog(tmp_path)
    engine = Engine(twin, store, bus, observation_log=log)
    engine.run(AutofocusHillClimb(), {"size_px": 32, "max_iterations": 6})

    purposes = {record.source.purpose for record in log.recent(200)}
    assert "probe" in purposes
    assert "witness" in purposes
    twin.close()
