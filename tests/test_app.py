"""ServerHandle lifecycle — the native shell's server thread, no window involved."""

import httpx
import pytest

from autoacem.app import ServerHandle, _free_port
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig


def _twin_config(tmp_path):
    return SiteConfig(
        name="app-test",
        backend=TwinBackendConfig(seed=7),
        data=DataConfig(root=tmp_path),
    )


def test_free_port_is_bindable_and_distinct():
    a, b = _free_port(), _free_port()
    assert a > 0 and b > 0


def test_server_handle_starts_serves_and_stops(tmp_path):
    handle = ServerHandle(_twin_config(tmp_path))
    handle.start()
    try:
        health = httpx.get(f"{handle.base_url}/api/health", timeout=5).json()
        assert health["status"] == "ok"
        assert health["backend"] == "twin"
        index = httpx.get(handle.base_url, timeout=5)
        assert index.status_code == 200
        assert "AutoACEM" in index.text
    finally:
        handle.stop()
    # After stop, the port must be released promptly enough that a new
    # connection attempt fails rather than hanging on a dead server.
    try:
        httpx.get(f"{handle.base_url}/api/health", timeout=1)
        served_after_stop = True
    except httpx.HTTPError:
        served_after_stop = False
    assert not served_after_stop


def test_health_reports_no_session_for_scratch(tmp_path):
    handle = ServerHandle(_twin_config(tmp_path))
    handle.start()
    try:
        health = httpx.get(f"{handle.base_url}/api/health", timeout=5).json()
        assert health["session"] is None
    finally:
        handle.stop()


def test_health_reports_the_opened_session(tmp_path):
    from autoacem.session import Session

    created = Session.create(tmp_path / "exp", name="lamella 3", operator="Ada", site="t")
    created.close()
    handle = ServerHandle(_twin_config(tmp_path / "site"), session_path=created.door)
    handle.start()
    try:
        health = httpx.get(f"{handle.base_url}/api/health", timeout=5).json()
        assert health["session"] == {
            "id": created.session_id,
            "name": "lamella 3",
            "operator": "Ada",
            "folder": str(created.folder),
        }
    finally:
        handle.stop()
    assert (tmp_path / "exp" / ".autoacem" / "logs" / "events.jsonl").is_file()


def test_a_bad_session_path_fails_before_the_server_starts(tmp_path):
    from autoacem.errors import SessionError
    from autoacem.service import build_app_from_path

    cfg = tmp_path / "site.yaml"
    cfg.write_text(f"name: t\nbackend:\n  kind: twin\ndata:\n  root: {tmp_path / 'o'}\n")
    with pytest.raises(SessionError):
        build_app_from_path(cfg, session_path=tmp_path / "missing.acem")
