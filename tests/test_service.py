"""Service-layer tests: FastAPI endpoints against the digital twin, in-process."""

from __future__ import annotations

import json
import struct
import time
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

import autoacem
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.instrument.types import OpticalMode
from autoacem.png import to_png_gray8
from autoacem.recipes import RECIPES
from autoacem.recipes.engine import Recipe, RecipeContext
from autoacem.service import create_app

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _site_config(tmp_path: Path) -> SiteConfig:
    return SiteConfig(
        name="service-twin",
        backend=TwinBackendConfig(seed=3, particle_count=200),
        data=DataConfig(root=tmp_path / "outputs"),
    )


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(_site_config(tmp_path))) as test_client:
        yield test_client


def _wait_for_finish(
    client: TestClient, run_id: str, timeout_s: float = 30.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        response = client.get(f"/api/runs/{run_id}")
        assert response.status_code == 200
        detail = response.json()
        if detail["state"] != "running":
            return detail
        time.sleep(0.02)
    pytest.fail(f"run {run_id} did not finish within {timeout_s} s")


# ---------------------------------------------------------------------------
# health / recipes / index
# ---------------------------------------------------------------------------


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["version"] == autoacem.__version__
    assert payload["site"] == "service-twin"
    assert payload["backend"] == "twin"
    assert payload["instrument"] == {
        "vendor": "AutoACEM",
        "model": "Digital Twin",
        "backend": "twin",
    }


def test_recipes_listing_has_schemas(client: TestClient) -> None:
    response = client.get("/api/recipes")
    assert response.status_code == 200
    by_name = {entry["name"]: entry for entry in response.json()}
    assert {"single_haadf", "autofocus_hill_climb"} <= set(by_name)

    single = by_name["single_haadf"]
    assert single["optical_mode"] == "stem"
    assert single["title"]
    assert "size_px" in single["schema"]["properties"]
    assert "detector" in single["schema"]["properties"]

    autofocus = by_name["autofocus_hill_climb"]
    assert autofocus["optical_mode"] == "stem"
    assert "initial_step_m" in autofocus["schema"]["properties"]


def test_index_serves_html(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


# ---------------------------------------------------------------------------
# lifespan
# ---------------------------------------------------------------------------


def test_session_closes_even_when_the_microscope_fails_to_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A realistic failure at the instrument (AutoScript unreachable) must not leak an
    open session: the audit log needs a matched session.opened/closed pair, not an open
    with no close."""
    from autoacem.errors import AdapterError

    def _boom(config: SiteConfig) -> None:
        raise AdapterError("boom")

    monkeypatch.setattr("autoacem.service.create_microscope", _boom)
    root = tmp_path / "outputs"
    config = SiteConfig(name="boom-test", backend=TwinBackendConfig(), data=DataConfig(root=root))
    app = create_app(config)

    with pytest.raises(AdapterError), TestClient(app):
        pass

    events = [
        json.loads(line)
        for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    kinds = [e["kind"] for e in events if e["kind"].startswith("session.")]
    assert kinds == ["session.opened", "session.closed"]


# ---------------------------------------------------------------------------
# run lifecycle
# ---------------------------------------------------------------------------


def test_run_single_haadf_lifecycle(client: TestClient) -> None:
    response = client.post(
        "/api/runs",
        json={"recipe": "single_haadf", "params": {"size_px": 64, "dwell_time_s": 2e-7}},
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    assert len(run_id) == 8
    int(run_id, 16)  # 8 hex digits

    detail = _wait_for_finish(client, run_id)
    assert detail["state"] == "succeeded"
    assert detail["error"] is None
    assert detail["finished_at"] is not None
    result = detail["result"]
    assert result["succeeded"] is True
    assert len(result["data_keys"]) == 1
    assert detail["events_count"] > 0

    listing = client.get("/api/runs").json()
    assert listing[0]["run_id"] == run_id  # newest first
    assert listing[0]["state"] == "succeeded"

    page = client.get(f"/api/runs/{run_id}/events", params={"after": 0}).json()
    assert len(page["events"]) > 0
    assert page["next"] == len(page["events"])
    kinds = {event["kind"] for event in page["events"]}
    assert "recipe.started" in kinds
    assert "recipe.finished" in kinds

    tail = client.get(f"/api/runs/{run_id}/events", params={"after": page["next"]}).json()
    assert tail["events"] == []
    assert tail["next"] == page["next"]

    key = result["data_keys"][0]
    assert key in client.get("/api/data").json()["keys"]

    info = client.get(f"/api/data/{key}").json()
    assert info["key"] == key
    assert info["frames"] == 1
    assert info["metadata"]["detector"] == "HAADF"

    png_response = client.get(f"/api/data/{key}/frames/0.png")
    assert png_response.status_code == 200
    assert png_response.headers["content-type"] == "image/png"
    assert png_response.content.startswith(PNG_SIGNATURE)

    assert client.get(f"/api/data/{key}/frames/5.png").status_code == 404


def test_unknown_recipe_returns_404(client: TestClient) -> None:
    response = client.post("/api/runs", json={"recipe": "does_not_exist", "params": {}})
    assert response.status_code == 404
    assert "detail" in response.json()


def test_unknown_run_returns_404(client: TestClient) -> None:
    assert client.get("/api/runs/deadbeef").status_code == 404
    assert client.get("/api/runs/deadbeef/events").status_code == 404


def test_unknown_data_key_returns_404(client: TestClient) -> None:
    assert client.get("/api/data/no-such-key").status_code == 404
    assert client.get("/api/data/no-such-key/frames/0.png").status_code == 404


# ---------------------------------------------------------------------------
# single-run-at-a-time discipline
# ---------------------------------------------------------------------------


class _SlowNoop(Recipe):
    """Test-only recipe that sleeps so a second POST can observe the busy state."""

    name: ClassVar[str] = "slow_noop"
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(BaseModel):
        duration_s: float = 0.5

    def run(self, ctx: RecipeContext, params: Any) -> dict[str, Any]:
        time.sleep(params.duration_s)
        return {"slept_s": params.duration_s}


def test_second_run_rejected_while_first_active(tmp_path: Path) -> None:
    recipes = {**RECIPES, _SlowNoop.name: _SlowNoop}
    with TestClient(create_app(_site_config(tmp_path), recipes=recipes)) as client:
        first = client.post("/api/runs", json={"recipe": "slow_noop", "params": {}})
        assert first.status_code == 202
        run_id = first.json()["run_id"]

        second = client.post("/api/runs", json={"recipe": "slow_noop", "params": {}})
        assert second.status_code == 409
        body = second.json()
        assert body["run_id"] == run_id
        assert "detail" in body

        detail = _wait_for_finish(client, run_id)
        assert detail["state"] == "succeeded"
        assert detail["result"]["summary"]["slept_s"] == pytest.approx(0.5)

        # The mutex is released: a fresh run is admitted again.
        third = client.post("/api/runs", json={"recipe": "slow_noop", "params": {"duration_s": 0.01}})
        assert third.status_code == 202
        assert _wait_for_finish(client, third.json()["run_id"])["state"] == "succeeded"


# ---------------------------------------------------------------------------
# the sample on the twin's stage
# ---------------------------------------------------------------------------


def test_twin_sample_routes_load_and_report_and_refuse_during_a_run(tmp_path: Path) -> None:
    recipes = {**RECIPES, _SlowNoop.name: _SlowNoop}
    with TestClient(create_app(_site_config(tmp_path), recipes=recipes)) as client:
        current = client.get("/api/twin/truth/sample")
        assert current.status_code == 200 and current.json()["sample"]["kind"] == "nanoparticles"
        # The spec is truth (DESIGN §3.42): no longer read where the operator loads a sample.
        assert client.get("/api/twin/sample").status_code == 405

        loaded = client.post(
            "/api/twin/sample", json={"kind": "au_holey", "seed": 5, "particle_count": 80}
        )
        assert loaded.status_code == 200
        assert loaded.json()["sample"]["kind"] == "au_holey"
        assert loaded.json()["sample"]["seed"] == 5
        assert client.get("/api/twin/truth/sample").json()["sample"]["kind"] == "au_holey"

        refused = client.post("/api/twin/sample", json={"kind": "graphene"})  # analytic twin
        assert refused.status_code == 400 and "analytic" in refused.json()["detail"]

        started = client.post(
            "/api/runs", json={"recipe": "slow_noop", "params": {"duration_s": 0.4}}
        )
        assert started.status_code == 202
        busy = client.post("/api/twin/sample", json={"kind": "nanoparticles"})
        assert busy.status_code == 409 and busy.json()["run_id"] == started.json()["run_id"]
        _wait_for_finish(client, started.json()["run_id"])
        assert client.post("/api/twin/sample", json={"kind": "nanoparticles"}).status_code == 200


def test_twin_probe_current_routes_read_declare_and_refuse_during_a_run(tmp_path: Path) -> None:
    recipes = {**RECIPES, _SlowNoop.name: _SlowNoop}
    with TestClient(create_app(_site_config(tmp_path), recipes=recipes)) as client:
        current = client.get("/api/twin/probe-current")
        assert current.status_code == 200
        assert current.json()["probe_current_a"] == pytest.approx(30e-12)  # the shipped placeholder

        declared = client.post("/api/twin/probe-current", json={"probe_current_a": 40e-12})
        assert declared.status_code == 200
        assert declared.json()["probe_current_a"] == pytest.approx(40e-12)
        assert client.get("/api/twin/probe-current").json()["probe_current_a"] == pytest.approx(
            40e-12
        )

        refused = client.post("/api/twin/probe-current", json={"probe_current_a": 0.0})
        assert refused.status_code == 422  # the body's own rule: positive amperes

        started = client.post(
            "/api/runs", json={"recipe": "slow_noop", "params": {"duration_s": 0.4}}
        )
        assert started.status_code == 202
        busy = client.post("/api/twin/probe-current", json={"probe_current_a": 50e-12})
        assert busy.status_code == 409 and busy.json()["run_id"] == started.json()["run_id"]
        assert client.get("/api/twin/probe-current").json()["probe_current_a"] == pytest.approx(
            40e-12
        )  # the run kept the current it was told
        _wait_for_finish(client, started.json()["run_id"])
        after = client.post("/api/twin/probe-current", json={"probe_current_a": 50e-12})
        assert after.status_code == 200


def _door(tmp_path: Path) -> Path:
    """A closed work session next to the service's data root, by its door."""
    from autoacem.session import Session

    session = Session.create(tmp_path / "exp", name="twin day", operator="Zhang", site="t")
    door = session.door
    assert door is not None
    session.close()
    return door


def test_a_sample_loaded_through_the_route_lands_in_the_session_door(tmp_path: Path) -> None:
    """Provenance is the point: the door must say what the pixels came from."""
    from autoacem.session import read_manifest

    door = _door(tmp_path)
    with TestClient(create_app(_site_config(tmp_path), session_path=door)) as client:
        response = client.post("/api/twin/sample", json={"kind": "au_holey", "seed": 7})
        assert response.status_code == 200 and "warning" not in response.json()
    manifest = read_manifest(door)
    assert manifest.twin_sample is not None
    assert manifest.twin_sample["kind"] == "au_holey"
    assert manifest.twin_sample["seed"] == 7


def test_a_refused_provenance_write_is_a_warning_not_a_failed_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The swap already happened. A 500 here would tell the client the request
    failed while the instrument's world had in fact changed — the one answer
    that is worse than either truth. The share going offline is a warning."""
    from autoacem import session as session_module

    door = _door(tmp_path)
    with TestClient(create_app(_site_config(tmp_path), session_path=door)) as client:

        def _refuse(door_path: Path, manifest: object) -> None:
            raise OSError("the share went offline")

        monkeypatch.setattr(session_module, "write_manifest", _refuse)
        response = client.post("/api/twin/sample", json={"kind": "au_holey", "seed": 7})
        assert response.status_code == 200
        assert "the share went offline" in response.json()["warning"]
        assert response.json()["sample"]["kind"] == "au_holey"
        # Not merely the reply: the stage really did change under the failure.
        assert client.get("/api/twin/truth/sample").json()["sample"]["kind"] == "au_holey"


def test_the_sample_routes_answer_a_backend_that_lost_its_session(tmp_path: Path) -> None:
    """A closed hybrid raises from current_sample; that is a sentence, not a 500."""
    from autoacem.errors import AdapterError

    class _Closed:
        def current_sample(self) -> None:
            raise AdapterError("the connection is closed")

        def load_sample(self, spec: object) -> None:
            raise AdapterError("the connection is closed")

    with TestClient(create_app(_site_config(tmp_path))) as client:
        client.app.state.microscope = _Closed()
        reported = client.get("/api/twin/truth/sample")
        assert reported.status_code == 400 and "closed" in reported.json()["detail"]
        loaded = client.post("/api/twin/sample", json={"kind": "au_holey"})
        assert loaded.status_code == 400 and "closed" in loaded.json()["detail"]


def test_a_load_the_backend_cannot_report_still_answers_the_request(tmp_path: Path) -> None:
    """Between the load and the read-back the world has already changed.

    A backend whose ``load_sample`` succeeded and whose ``current_sample``
    then raises must not turn into a 500: that reads as "nothing happened"
    about an instrument that is now carrying a different sample. The request
    body stands in, the same bargain the provenance warning makes.
    """
    from autoacem.errors import AdapterError

    class _Mute:
        def __init__(self) -> None:
            self.loaded: object = None

        def current_sample(self) -> None:
            raise AdapterError("the connection dropped after the load")

        def load_sample(self, spec: object) -> None:
            self.loaded = spec

    backend = _Mute()
    with TestClient(create_app(_site_config(tmp_path))) as client:
        client.app.state.microscope = backend
        response = client.post("/api/twin/sample", json={"kind": "au_holey", "seed": 3})
        assert response.status_code == 200
        sample = response.json()["sample"]
        assert sample["kind"] == "au_holey" and sample["seed"] == 3
        assert backend.loaded is not None  # the load itself did happen


# ---------------------------------------------------------------------------
# png writer
# ---------------------------------------------------------------------------


def _decode_png_gray8(data: bytes) -> np.ndarray:
    """Parse the PNG byte stream (checking CRCs) back into a uint8 image."""
    assert data.startswith(PNG_SIGNATURE)
    pos = len(PNG_SIGNATURE)
    width = height = None
    idat = b""
    tags: list[bytes] = []
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        assert crc == (zlib.crc32(tag + payload) & 0xFFFFFFFF)
        tags.append(tag)
        if tag == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", payload[:10])
            assert bit_depth == 8
            assert color_type == 0  # grayscale
        elif tag == b"IDAT":
            idat += payload
        pos += 12 + length
    assert pos == len(data)
    assert tags[0] == b"IHDR"
    assert tags[-1] == b"IEND"
    assert width is not None and height is not None
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, width + 1)
    assert np.all(rows[:, 0] == 0)  # filter type 0 on every scanline
    return rows[:, 1:]


def test_to_png_gray8_gradient() -> None:
    gradient = np.linspace(0.0, 4095.0, 48 * 64).reshape(48, 64)
    pixels = _decode_png_gray8(to_png_gray8(gradient))
    assert pixels.shape == (48, 64)
    assert int(pixels.min()) == 0
    assert int(pixels.max()) == 255
    # Percentile stretch is monotone, so the raster order stays nondecreasing.
    assert np.all(np.diff(pixels.astype(np.int32).ravel()) >= 0)


def test_to_png_gray8_constant() -> None:
    pixels = _decode_png_gray8(to_png_gray8(np.full((32, 32), 7.5)))
    assert pixels.shape == (32, 32)
    assert np.all(pixels == 128)  # constant image renders mid-gray, not divide-by-zero


def test_encode_png_gray8_is_lossless_for_uint8() -> None:
    """The raw entry point must not restretch — the survey-map SVG normalizes
    tiles against the map's global levels before encoding."""
    from autoacem.png import encode_png_gray8

    values = (np.arange(32 * 32, dtype=np.uint16) % 256).astype(np.uint8).reshape(32, 32)
    pixels = _decode_png_gray8(encode_png_gray8(values))
    assert np.array_equal(pixels, values)
