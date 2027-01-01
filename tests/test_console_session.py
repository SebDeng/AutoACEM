"""The console bound to a work session: layout under the hidden tree, title, scratch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.errors import AdapterError
from autoacem.qtui.console import ConsoleWindow, relaunch_console, run_console
from autoacem.qtui.session_chooser import SessionChoice
from autoacem.session import RECENTS_NAME, RecentSessions, Session, read_manifest


def _twin_config(root: Path) -> SiteConfig:
    return SiteConfig(
        name="console-test", backend=TwinBackendConfig(seed=7), data=DataConfig(root=root)
    )


def _door(tmp_path: Path) -> Path:
    session = Session.create(tmp_path / "exp", name="lamella 3", operator="Ada", site="t")
    session.close()
    assert session.door is not None
    return session.door


def _write_config(tmp_path: Path) -> tuple[Path, Path]:
    """A minimal on-disk site config for ``run_console``, which loads its
    own config file rather than taking a ``SiteConfig`` object."""
    root = tmp_path / "outputs"
    cfg = tmp_path / "site.yaml"
    cfg.write_text(
        "name: console-run-test\n"
        "backend:\n"
        "  kind: twin\n"
        "  seed: 7\n"
        "data:\n"
        f'  root: "{root.as_posix()}"\n',
        encoding="utf-8",
    )
    return cfg, root


def _recording_console_window(built: list[ConsoleWindow]) -> type[ConsoleWindow]:
    """A ``ConsoleWindow`` subclass that records every real instance built,
    so ``run_console``'s wiring can be asserted on without a blocking
    ``QApplication.exec()`` event loop."""

    class _Recording(ConsoleWindow):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

    return _Recording


def test_a_session_console_keeps_its_layout_in_the_hidden_tree(qtbot, tmp_path: Path) -> None:
    root = tmp_path / "site"
    window = ConsoleWindow(_twin_config(root), session_path=_door(tmp_path))
    qtbot.addWidget(window)
    try:
        assert window.session.name == "lamella 3"
        assert read_manifest(window.session.door).session_id == window.session.session_id
        assert "lamella 3" in window.windowTitle() and "Ada" in window.windowTitle()
        window._save_layout()
        assert (tmp_path / "exp" / ".autoacem" / "layout.json").is_file()
        assert not (root / "layout.json").exists()
        assert not (root / "session.json").exists()
    finally:
        window.close()
    assert (tmp_path / "exp" / ".autoacem" / "logs" / "events.jsonl").is_file()


def test_a_scratch_console_is_todays_console(qtbot, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    window = ConsoleWindow(_twin_config(root))
    qtbot.addWidget(window)
    try:
        assert window.session.is_scratch
        assert window.windowTitle() == "AutoACEM — scratch"
        window._save_layout()
        assert (root / "layout.json").is_file()
    finally:
        window.close()


def test_scratch_falls_back_to_the_legacy_session_json_once(qtbot, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    root.mkdir()
    (root / "session.json").write_text("{}", encoding="utf-8")
    window = ConsoleWindow(_twin_config(root))
    qtbot.addWidget(window)
    try:
        assert window._layout_source() == root / "session.json"
        window._save_layout()
        assert window._layout_source() == root / "layout.json"
    finally:
        window.close()


def test_a_session_close_on_construction_failure_still_closes_the_session(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after the session is opened (e.g. the microscope adapter
    raising) must not leak the session's open event sinks: close() must
    still run, so both session.opened and session.closed land in the log.
    """
    door = _door(tmp_path)

    def _boom(config):
        raise AdapterError("boom")

    monkeypatch.setattr("autoacem.qtui.console.create_microscope", _boom)

    with pytest.raises(AdapterError):
        ConsoleWindow(_twin_config(tmp_path / "site"), session_path=door)

    events_path = tmp_path / "exp" / ".autoacem" / "logs" / "events.jsonl"
    assert events_path.is_file()
    text = events_path.read_text(encoding="utf-8")
    assert "session.opened" in text
    assert "session.closed" in text


def test_run_console_returns_early_when_the_chooser_is_cancelled(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _root = _write_config(tmp_path)
    built: list[ConsoleWindow] = []

    monkeypatch.setattr("autoacem.qtui.console.ConsoleWindow", _recording_console_window(built))
    monkeypatch.setattr(
        "autoacem.qtui.session_chooser.choose_session", lambda config, parent=None: None
    )
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)

    rc = run_console(str(cfg))

    assert rc == 0
    assert built == []  # cancelled: no console, no unattributed data


def test_run_console_opens_a_scratch_window_when_the_chooser_picks_scratch(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _root = _write_config(tmp_path)
    built: list[ConsoleWindow] = []
    chooser_calls: list[object] = []

    def _pick_scratch(config: object, parent: object = None) -> SessionChoice:
        chooser_calls.append(config)
        return SessionChoice("scratch", None)

    monkeypatch.setattr("autoacem.qtui.console.ConsoleWindow", _recording_console_window(built))
    monkeypatch.setattr("autoacem.qtui.session_chooser.choose_session", _pick_scratch)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)

    rc = run_console(str(cfg))

    assert rc == 0
    assert len(chooser_calls) == 1  # no door and not scratch: the chooser runs
    assert len(built) == 1
    window = built[0]
    try:
        assert window.session.is_scratch
    finally:
        window.close()


def test_run_console_skips_the_chooser_when_a_session_path_is_given(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, root = _write_config(tmp_path)
    door = _door(tmp_path)
    built: list[ConsoleWindow] = []
    chooser_calls: list[object] = []

    def _unexpected_chooser(config: object, parent: object = None) -> None:
        chooser_calls.append(config)

    monkeypatch.setattr("autoacem.qtui.console.ConsoleWindow", _recording_console_window(built))
    monkeypatch.setattr("autoacem.qtui.session_chooser.choose_session", _unexpected_chooser)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)

    rc = run_console(str(cfg), session_path=door)

    assert rc == 0
    assert chooser_calls == []  # a door was given: the chooser is never consulted
    assert len(built) == 1
    window = built[0]
    try:
        assert window.session.door == door
        recents = RecentSessions(root / RECENTS_NAME).load()
        assert any(entry.door == door.resolve() for entry in recents)
    finally:
        window.close()


def test_switching_relaunches_after_a_clean_close(qtbot, tmp_path: Path) -> None:
    from PySide6.QtCore import QMimeData, QUrl

    from autoacem.qtui.console import doors_in_mime

    launched: list[Path] = []
    window = ConsoleWindow(
        _twin_config(tmp_path / "site"),
        config_path=tmp_path / "site.yaml",
        relauncher=launched.append,
    )
    qtbot.addWidget(window)
    titles = [a.text() for a in window.menuBar().actions()]
    assert titles[0] == "File"
    file_actions = [a.text() for a in window.menuBar().actions()[0].menu().actions() if a.text()]
    assert "New session…" in file_actions and "Open session…" in file_actions
    assert "Recent" in file_actions and "Reveal session folder" in file_actions

    door = _door(tmp_path)
    upper = tmp_path / "OTHER.ACEM"
    mime = QMimeData()
    mime.setUrls(
        [
            QUrl.fromLocalFile(str(door)),
            QUrl.fromLocalFile(str(upper)),  # Explorer happily produces .ACEM
            QUrl.fromLocalFile(str(tmp_path / "x.txt")),
        ]
    )
    assert doors_in_mime(mime) == [door, upper]

    assert window.switch_to_session(door) is True
    assert launched == [door]
    assert not window.isVisible()


def test_switching_is_refused_while_a_run_is_active(qtbot, tmp_path: Path) -> None:
    launched: list[Path] = []
    window = ConsoleWindow(
        _twin_config(tmp_path / "site"),
        config_path=tmp_path / "site.yaml",
        relauncher=launched.append,
    )
    qtbot.addWidget(window)
    window.show()
    window._active_run_id = "run-1"
    try:
        assert window.switch_to_session(_door(tmp_path)) is False
        assert launched == []
        assert "refused" in window.statusBar().currentMessage()
    finally:
        window._active_run_id = None
        window.close()


def test_switching_needs_a_config_path_to_relaunch_with(qtbot, tmp_path: Path) -> None:
    window = ConsoleWindow(_twin_config(tmp_path / "site"))
    qtbot.addWidget(window)
    window.show()
    try:
        assert window.switch_to_session(_door(tmp_path)) is False
        assert "config" in window.statusBar().currentMessage()
    finally:
        window.close()


def test_switching_still_relaunches_when_teardown_raises(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched: list[Path] = []
    window = ConsoleWindow(
        _twin_config(tmp_path / "site"),
        config_path=tmp_path / "site.yaml",
        relauncher=launched.append,
    )
    qtbot.addWidget(window)

    def _boom() -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(window._microscope, "close", _boom)

    door = _door(tmp_path)
    assert window.switch_to_session(door) is True
    assert launched == [door]


def test_a_relauncher_that_raises_refuses_the_switch_instead_of_escaping(
    qtbot, tmp_path: Path
) -> None:
    """The relaunch is the last statement of closeEvent: an exception there
    escapes into Qt's event dispatch with the old console already torn down."""

    def _boom(door: Path) -> None:
        raise OSError("the interpreter is gone")

    window = ConsoleWindow(
        _twin_config(tmp_path / "site"),
        config_path=tmp_path / "site.yaml",
        relauncher=_boom,
    )
    qtbot.addWidget(window)
    assert window.switch_to_session(_door(tmp_path)) is False


def test_run_console_shows_a_dialog_when_the_door_cannot_be_opened(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under pythonw — the .acem double-click — sys.stderr is None, so the
    printed error reached nobody and a corrupt or missing door looked exactly
    like nothing happening at all."""
    cfg, _root = _write_config(tmp_path)
    shown: list[tuple[object, ...]] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kw: shown.append(args))

    rc = run_console(str(cfg), session_path=tmp_path / "missing.acem")

    assert rc == 1
    assert len(shown) == 1
    assert "missing.acem" in str(shown[0][2])


def test_run_console_reports_the_failure_with_no_stderr_at_all(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _root = _write_config(tmp_path)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kw: None)
    monkeypatch.setattr(sys, "stderr", None)
    assert run_console(str(cfg), session_path=tmp_path / "missing.acem") == 1


def test_relaunch_console_runs_this_interpreter_on_this_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The argv the switch depends on; nothing else asserts it."""
    calls: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(
        "autoacem.qtui.console.subprocess.Popen",
        lambda args, **kwargs: calls.append((args, kwargs)),
    )

    relaunch_console(Path("site.yaml"), Path("x.acem"))

    ((args, kwargs),) = calls
    assert args == [
        sys.executable,
        "-m",
        "autoacem",
        "console",
        "--config",
        "site.yaml",
        "--session",
        "x.acem",
    ]
    assert kwargs["start_new_session"] is True


def test_banking_the_stage_saves_a_bare_manual_position(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = ConsoleWindow(_twin_config(tmp_path / "site"), session_path=_door(tmp_path))
    qtbot.addWidget(window)
    try:
        monkeypatch.setattr(
            "autoacem.qtui.console.QInputDialog.getText", lambda *a, **kw: ("  edge  ", True)
        )
        window._on_position_bank()
        (banked,) = window._position_store.list()
        assert banked.label == "edge" and banked.kind == "manual"
        assert banked.recipe is None and banked.data_key is None
    finally:
        window.close()


def test_switching_to_a_vanished_door_drops_it_from_the_recents(qtbot, tmp_path: Path) -> None:
    """The File > Recent route is exactly where a moved session shows up."""
    root = tmp_path / "site"
    door = _door(tmp_path)
    recents = RecentSessions(root / RECENTS_NAME)
    session = Session.open(door)
    recents.touch(session)
    session.close()
    door.unlink()

    window = ConsoleWindow(_twin_config(root), config_path=tmp_path / "site.yaml")
    qtbot.addWidget(window)
    window.show()
    try:
        assert window.switch_to_session(door) is False
        assert recents.load() == []
    finally:
        window.close()
