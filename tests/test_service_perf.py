"""Communication and resource-bound behaviors of the service layer.

These exist because a session is long: runs accumulate, events pour
out of long recipes, and the gallery refetches images — nothing may grow or
re-transfer without bounds.
"""

from __future__ import annotations

import json
import struct
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.events import Event
from autoacem.instrument.types import OpticalMode
from autoacem.recipes import RECIPES
from autoacem.recipes.engine import Recipe, RecipeContext
from autoacem.service import EVENT_WINDOW, RUN_RETENTION, EventWindow, create_app


class _Noop(Recipe):
    """Instant recipe used to exercise run bookkeeping cheaply."""

    name: ClassVar[str] = "noop"
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(BaseModel):
        pass

    def run(self, ctx: RecipeContext, params: _Noop.Params) -> dict[str, Any]:
        return {}


def _config(tmp_path: Path) -> SiteConfig:
    return SiteConfig(
        name="perf-twin",
        backend=TwinBackendConfig(seed=3, particle_count=50),
        data=DataConfig(root=tmp_path / "outputs"),
    )


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    registry = dict(RECIPES)
    registry["noop"] = _Noop
    with TestClient(create_app(_config(tmp_path), recipes=registry)) as test_client:
        yield test_client


def _finish(client: TestClient, run_id: str, timeout_s: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["state"] != "running":
            return detail
        time.sleep(0.02)
    pytest.fail(f"run {run_id} did not finish")


# ---------------------------------------------------------------------------
# EventWindow: bounded, cursor-stable
# ---------------------------------------------------------------------------


def _event(i: int) -> Event:
    return Event(time=datetime.now(UTC), source="test", kind="tick", payload={"i": i})


def test_event_window_caps_memory_but_keeps_cursors() -> None:
    window = EventWindow(cap=100)
    for i in range(250):
        window.append(_event(i))
    assert window.total == 250
    tail, cursor = window.since(0)
    assert cursor == 250
    assert len(tail) == 100  # only the window survives in RAM
    assert tail[0].payload["i"] == 150
    recent, cursor2 = window.since(240)
    assert [e.payload["i"] for e in recent] == list(range(240, 250))
    assert cursor2 == 250
    nothing, cursor3 = window.since(250)
    assert nothing == [] and cursor3 == 250


def test_default_event_window_is_bounded() -> None:
    assert EVENT_WINDOW >= 1000  # roomy but finite


# ---------------------------------------------------------------------------
# run retention
# ---------------------------------------------------------------------------


def test_run_history_is_bounded(client: TestClient) -> None:
    first_id = client.post("/api/runs", json={"recipe": "noop", "params": {}}).json()["run_id"]
    _finish(client, first_id)
    for _ in range(RUN_RETENTION + 5):
        run_id = client.post("/api/runs", json={"recipe": "noop", "params": {}}).json()["run_id"]
        _finish(client, run_id)
    runs = client.get("/api/runs").json()
    assert len(runs) <= RUN_RETENTION
    assert runs[0]["run_id"] == run_id  # newest kept
    assert client.get(f"/api/runs/{first_id}").status_code == 404  # oldest evicted


# ---------------------------------------------------------------------------
# frame PNG caching + thumbnails
# ---------------------------------------------------------------------------


def _png_dimensions(blob: bytes) -> tuple[int, int]:
    width, height = struct.unpack(">II", blob[16:24])
    return width, height


def test_frame_png_is_cacheable_and_thumbnalable(client: TestClient) -> None:
    run_id = client.post(
        "/api/runs", json={"recipe": "single_haadf", "params": {"size_px": 256}}
    ).json()["run_id"]
    detail = _finish(client, run_id)
    key = detail["result"]["data_keys"][0]

    full = client.get(f"/api/data/{key}/frames/0.png")
    assert full.status_code == 200
    assert "immutable" in full.headers["cache-control"]
    etag = full.headers["etag"]
    assert _png_dimensions(full.content) == (256, 256)

    not_modified = client.get(
        f"/api/data/{key}/frames/0.png", headers={"If-None-Match": etag}
    )
    assert not_modified.status_code == 304
    assert not_modified.content == b""

    thumb = client.get(f"/api/data/{key}/frames/0.png?size=128")
    assert thumb.status_code == 200
    width, height = _png_dimensions(thumb.content)
    assert width <= 128 and height <= 128
    assert thumb.headers["etag"] != etag  # per-size cache identity


# ---------------------------------------------------------------------------
# SSE stream
# ---------------------------------------------------------------------------


def test_stream_replays_events_and_ends_with_state(client: TestClient) -> None:
    run_id = client.post(
        "/api/runs", json={"recipe": "single_haadf", "params": {"size_px": 64}}
    ).json()["run_id"]
    _finish(client, run_id)

    events: list[dict[str, Any]] = []
    final_state: dict[str, Any] | None = None
    with client.stream("GET", f"/api/runs/{run_id}/stream") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        current_event = "message"
        for line in response.iter_lines():
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = json.loads(line.split(":", 1)[1])
                if current_event == "state":
                    final_state = payload
                else:
                    events.append(payload)
                current_event = "message"
    assert final_state is not None and final_state["state"] == "succeeded"
    assert any(e["kind"] == "recipe.finished" for e in events)
    assert final_state["result"]["data_keys"]
