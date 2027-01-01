"""The Compute panel renders the manager's records and asks the manager to act; it never talks to a cluster."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from autoacem.compute.local import LocalCluster
from autoacem.compute.manager import ComputeManager
from autoacem.events import EventBus
from autoacem.qtui.panels import ComputePanel
from autoacem.session import Session
from compute_helpers import local_compute_config, store_fourd


@pytest.fixture(scope="module")
def fourd(tmp_path_factory: pytest.TempPathFactory) -> tuple[Session, str]:
    return store_fourd(tmp_path_factory.mktemp("session"))


def test_an_unconfigured_site_shows_why(qtbot) -> None:
    panel = ComputePanel()
    qtbot.addWidget(panel)
    assert "No compute plane" in panel._status.text()
    panel.set_manager(None, error="compute kind 'slurm-ssh' is not built yet")
    assert "not built yet" in panel._status.text() and panel.rows() == []


def test_tasks_appear_progress_and_finish_and_the_result_opens(qtbot, fourd: tuple[Session, str], tmp_path: Path) -> None:
    session, key = fourd
    bus = EventBus()
    config = local_compute_config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config, events=bus)
    panel = ComputePanel()
    qtbot.addWidget(panel)
    opened: list[str] = []
    panel.result_selected.connect(opened.append)
    bus.subscribe(panel.on_event)  # the console's bridge does this on the GUI thread
    try:
        panel.set_manager(manager)
        assert "ptyrad" in panel._status.text() and panel.rows() == []
        record = manager.submit("ptyrad", {"key": key, "niter": 3})
        rows = panel.rows()
        assert rows[0]["task_id"] == record.task_id and rows[0]["state"] == "queued"
        deadline = time.time() + 60
        while time.time() < deadline and not manager.task(record.task_id).is_terminal:
            manager.poll()
            time.sleep(0.2)
        panel.refresh()
        rows = panel.rows()
        assert rows[0]["state"] == "imported" and rows[0]["progress"].startswith("3/3")
        panel._table.selectRow(0)
        assert panel.selected_task() == record.task_id
        assert "Iter: 3" in panel._log.toPlainText()
        assert panel._open.isEnabled() and not panel._cancel.isEnabled()
        panel._open.click()
        assert opened == [manager.task(record.task_id).result["series_key"]]
    finally:
        manager.close()


def test_cancel_goes_through_the_signal_not_the_cluster(qtbot, fourd: tuple[Session, str], tmp_path: Path) -> None:
    session, key = fourd
    config = local_compute_config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    panel = ComputePanel()
    qtbot.addWidget(panel)
    asked: list[str] = []
    panel.cancel_requested.connect(asked.append)
    try:
        panel.set_manager(manager)
        record = manager.submit("ptyrad", {"key": key, "niter": 500})
        panel.refresh()
        panel._table.selectRow(0)
        assert panel._cancel.isEnabled()
        panel._cancel.click()
        assert asked == [record.task_id]
        manager.cancel(record.task_id)
        panel.refresh()
        assert panel.rows()[0]["state"] == "cancelled" and not panel._cancel.isEnabled()
    finally:
        manager.close()


def test_the_reconstruct_dialog_is_the_kinds_schema_with_the_series_as_a_choice(
    qtbot, fourd: tuple[Session, str], tmp_path: Path
) -> None:
    from autoacem.qtui.panels.compute_panel import ReconstructDialog

    session, key = fourd
    config = local_compute_config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    try:
        dialog = ReconstructDialog(manager, [key, "other-key"])
        qtbot.addWidget(dialog)
        values = dialog.values()
        assert values["key"] == key and values["niter"] == 600 and values["probe_modes"] == 10
        assert values["mirror"] is True and values["ht_v"] == 80e3
        # The panel enables the button only where the kind has a command, and
        # says so when the session holds nothing to reconstruct.
        panel = ComputePanel(fourd_keys=list)
        qtbot.addWidget(panel)
        panel.set_manager(manager)
        assert panel._reconstruct.isEnabled()
        panel._reconstruct.click()
        assert "no 4D series" in panel._status.text()
        bare = ComputePanel()
        qtbot.addWidget(bare)
        bare.set_manager(None)
        assert not bare._reconstruct.isEnabled()
    finally:
        manager.close()


def test_the_console_builds_the_compute_plane_from_its_config_and_closes_it(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from autoacem.compute import slurm
    from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
    from autoacem.qtui.console import ConsoleWindow

    plain = SiteConfig(name="t", backend=TwinBackendConfig(seed=7), data=DataConfig(root=tmp_path / "a"))
    window = ConsoleWindow(plain)
    qtbot.addWidget(window)
    try:
        assert window._compute is None and window._compute_error is None
        assert "compute" in window._sidebar.names() and "No compute plane" in window._compute_panel._status.text()
    finally:
        window.close()

    with_compute = SiteConfig(
        name="t",
        backend=TwinBackendConfig(seed=7),
        data=DataConfig(root=tmp_path / "b"),
        compute=local_compute_config(tmp_path / "c"),
    )
    window = ConsoleWindow(with_compute)
    qtbot.addWidget(window)
    manager = window._compute
    assert manager is not None and manager._thread is not None and manager._thread.is_alive()
    assert window._compute_panel.manager is manager and window._compute_panel._reconstruct.isEnabled()
    assert window._fourd_keys() == []  # an analytic twin session holds no 4D series yet
    window.close()
    assert manager._thread is None  # closed with the window: the poll thread is gone

    # A cluster whose login has lapsed: the console opens, the dock says what to do.
    def refused(self, argv, *, input=None, timeout=60.0):
        return subprocess.CompletedProcess(list(argv), 255, b"", b"u@h: Permission denied (keyboard-interactive).")

    monkeypatch.setattr(slurm.OpenSshTransport, "run", refused)
    lapsed = SiteConfig(
        name="t",
        backend=TwinBackendConfig(seed=7),
        data=DataConfig(root=tmp_path / "d"),
        compute={"kind": "slurm-ssh", "host": "h", "user": "u", "remote_root": "/r"},  # type: ignore[arg-type]
    )
    window = ConsoleWindow(lapsed)
    qtbot.addWidget(window)
    try:
        assert window._compute is None and "log in once first" in (window._compute_error or "")
        assert "log in once first" in window._compute_panel._status.text()
        assert not window._compute_menu.isEnabled()
    finally:
        window.close()


def test_the_gpu_card_offers_each_type_with_an_estimate_and_follows_the_lease(
    qtbot, fourd: tuple[Session, str], tmp_path: Path
) -> None:
    session, _key = fourd
    config = local_compute_config(tmp_path)
    manager = ComputeManager(session=session, cluster=LocalCluster(config.local_root()), config=config)
    panel = ComputePanel()
    qtbot.addWidget(panel)
    asked: list[tuple[str, float]] = []
    panel.lease_requested.connect(lambda t, h: asked.append((t, h)))
    released: list[bool] = []
    panel.release_requested.connect(lambda: released.append(True))
    try:
        assert not panel._request.isEnabled() and not panel._release.isEnabled()
        panel.set_manager(manager)
        assert panel._request.isEnabled() and not panel._release.isEnabled()
        assert panel._lease_label.text() == "No GPU held."
        panel._fill_request_menu()
        labels = [a.text() for a in panel._request_menu.actions() if a.text()]
        assert labels[0].startswith("B200 ×1 for 4 h — now") and labels[1].startswith("H200 ×1 for 4 h — now")
        assert labels[-1] == "Custom…"
        panel._request_menu.actions()[1].trigger()
        assert asked == [("h200", 4.0)]
        # The console acts on the signal; here we do what it would.
        manager.request_lease(gpu_type="h200", hours=1)
        panel.refresh()
        assert panel._lease_label.text().startswith("Requested H200 ×1 for 1 h — queued as job")
        assert not panel._request.isEnabled() and panel._release.isEnabled()
        deadline = time.time() + 30
        while time.time() < deadline and manager.lease().state != "active":
            manager.poll()
            time.sleep(0.1)
        panel.refresh()
        text = panel._lease_label.text()
        assert text.startswith("Holding") and "0 h 5" in text and "idle 0 min of 45" in text
        panel._release.click()
        assert released == [True]
        manager.release_lease()
        panel.refresh()
        assert "Release asked" in panel._lease_label.text()
        deadline = time.time() + 30
        while time.time() < deadline and manager.lease().is_held:
            manager.poll()
            time.sleep(0.1)
        panel.refresh()
        assert panel._lease_label.text() == "No GPU held. Last lease released (stop)."
        assert panel._request.isEnabled() and not panel._release.isEnabled()
        from autoacem.qtui.panels.compute_panel import RequestGpuDialog

        dialog = RequestGpuDialog(manager)
        qtbot.addWidget(dialog)
        assert dialog.values() == ("b200", 4.0)
        dialog._type.setCurrentIndex(1)
        dialog._hours.setValue(2.5)
        assert dialog.values() == ("h200", 2.5)
    finally:
        manager.close()
