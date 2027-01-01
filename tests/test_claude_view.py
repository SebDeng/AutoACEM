"""What Claude sees, both ways (DESIGN §3.26): the Read hook, `look`, Claude's view, ✻.

Twin and fakes only. The hook runs as Claude Code runs it, a subprocess fed a
PostToolUse event on stdin; the panel runs on a fake terminal and process, so
nothing here needs QtWebEngine or the network.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from autoacem.cli import main
from autoacem.config import ClaudeConfig, DataConfig, SiteConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition, utc_now
from autoacem.png import encode_png_rgb8
from autoacem.qtui.claude_panel import PASTE_SETTLE_MS, ClaudePanel
from autoacem.qtui.claude_view import ClaudeViewPane
from autoacem.terminal.claude import hook_settings, python_command
from autoacem.terminal.seen import ENV_VIEWS, image_from_event, read_spool, record
from autoacem.terminal.views import (
    caption,
    claude_dir,
    frame_info,
    load_sidecar,
    looks_dir,
    render,
    sent_dir,
    views_dir,
    write_picture,
)
from test_claude_terminal import _context, _FakeView, _Spawner


def _metadata(pixel_m: float = 10e-12, field_m: float = 10.24e-9) -> FrameMetadata:
    return FrameMetadata(
        acquired_at=utc_now(),
        detector="HAADF",
        optical_mode=OpticalMode.STEM,
        field_of_view_m=field_m,
        pixel_size_m=pixel_m,
        defocus_m=0.0,
        dwell_time_s=2e-6,
        stage=StagePosition(x=0.0, y=0.0),
        is_beam_blanked=False,
    )


def _png(path: Path, color: str = "#ff0000", size: int = 32) -> Path:
    image = QImage(size, size, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    path.parent.mkdir(parents=True, exist_ok=True)
    assert image.save(str(path), "PNG")
    return path


# -- the spool and the hook --------------------------------------------------------


def test_the_spool_keeps_events_in_order_and_skips_what_is_not_one(tmp_path: Path) -> None:
    spool = tmp_path / "views"
    first = record(spool, tmp_path / "a.png", "read")
    second = record(spool, tmp_path / "b.png", "sent", key="k")
    (spool / ".half-written.json.tmp").write_text("{", encoding="utf-8")
    (spool / "zz-not-json.json").write_text("{", encoding="utf-8")
    entries = read_spool(spool)
    assert [name for name, _ in entries] == [first.name, second.name]
    assert entries[1][1]["source"] == "sent" and entries[1][1]["key"] == "k"
    assert read_spool(spool, after=first.name) == entries[1:]
    assert read_spool(tmp_path / "nowhere") == []


def test_only_a_picture_claude_read_is_an_event(tmp_path: Path) -> None:
    picture = _png(tmp_path / "Präparat" / "frame.png")
    code = tmp_path / "plan.py"
    code.write_text("x = 1\n", encoding="utf-8")
    read = {"tool_name": "Read", "tool_input": {"file_path": str(picture)}}
    assert image_from_event(read) == picture
    relative = {
        "tool_name": "Read",
        "tool_input": {"file_path": "Präparat/frame.png"},
        "cwd": str(tmp_path),
    }
    assert image_from_event(relative) == picture
    assert image_from_event({"tool_name": "Read", "tool_input": {"file_path": str(code)}}) is None
    assert image_from_event({"tool_name": "Bash", "tool_input": {"command": "ls"}}) is None
    gone = {"tool_name": "Read", "tool_input": {"file_path": str(tmp_path / "gone.png")}}
    assert image_from_event(gone) is None


def _run_hook(command: list[str] | str, stdin: bytes, spool: Path, *, shell: bool = False):
    env = {**os.environ, ENV_VIEWS: str(spool)}
    return subprocess.run(
        command, input=stdin, env=env, capture_output=True, timeout=60, shell=shell, check=False
    )


def test_the_hook_reports_a_picture_and_never_fails_the_read(tmp_path: Path) -> None:
    spool = tmp_path / "views"
    picture = _png(tmp_path / "Präparat folder" / "haadf.png")
    event = {"tool_name": "Read", "tool_input": {"file_path": str(picture)}, "cwd": str(tmp_path)}
    hook = [sys.executable, "-m", "autoacem.terminal.seen"]
    done = _run_hook(hook, json.dumps(event, ensure_ascii=False).encode("utf-8"), spool)
    assert done.returncode == 0 and done.stdout == b""
    ((_, entry),) = read_spool(spool)
    assert entry["image"] == str(picture) and entry["source"] == "read"
    # Code is not a picture; garbage is not an event; neither fails the tool.
    code_event = {"tool_name": "Read", "tool_input": {"file_path": __file__}}
    assert _run_hook(hook, json.dumps(code_event).encode(), spool).returncode == 0
    assert _run_hook(hook, b"not json", spool).returncode == 0
    assert len(read_spool(spool)) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="the hook shell is Git Bash there")
def test_the_hook_command_runs_as_written_in_the_settings(tmp_path: Path) -> None:
    command = hook_settings(python_command())["hooks"]["PostToolUse"][0]["hooks"][0]["command"]
    picture = _png(tmp_path / "p.png")
    event = {"tool_name": "Read", "tool_input": {"file_path": str(picture)}}
    done = _run_hook(command, json.dumps(event).encode(), tmp_path / "v", shell=True)
    assert done.returncode == 0 and len(read_spool(tmp_path / "v")) == 1
    assert shlex.split(command)[0] == sys.executable


def test_the_interpreter_is_quoted_only_when_it_must_be() -> None:
    assert python_command("/venv/bin/python") == "/venv/bin/python"
    assert python_command("/my venv/bin/python") == '"/my venv/bin/python"'


# -- pictures --------------------------------------------------------------------


def test_a_frame_renders_at_its_own_pixels_through_the_levels_and_the_colormap() -> None:
    data = np.array([[0.0, 50.0], [100.0, np.nan]])
    gray = render(data, levels=(0.0, 100.0))
    assert gray.pixels.tolist() == [[0, 128], [255, 0]] and gray.binning == 1
    lut = np.zeros((256, 4), dtype=np.uint8)
    lut[:, 0] = np.arange(256)  # red ramp
    lut[:, 3] = 255
    colour = render(data, levels=(0.0, 100.0), lut=lut)
    assert colour.pixels.shape == (2, 2, 3) and colour.pixels[1, 0].tolist() == [255, 0, 0]
    big = render(np.random.default_rng(0).normal(size=(4100, 3000)))
    assert big.binning == 3 and big.pixels.shape == (1366, 1000)
    with pytest.raises(ValueError):
        render(np.zeros((2, 2, 2, 2)))


def test_a_picture_is_written_with_a_sidecar_and_a_caption(tmp_path: Path) -> None:
    rendered = render(np.arange(64.0).reshape(8, 8))
    info = frame_info(_metadata(), key="single-haadf-x", frame=0, count=3, shape=(8, 8))
    png = write_picture(tmp_path / "claude" / "looks", "single-haadf-x/f0", rendered, info)
    assert png.name == "single-haadf-x_f0.png"
    image = QImage(str(png))
    assert image.width() == 8 and image.height() == 8
    sidecar = load_sidecar(png, tmp_path / "claude")
    assert sidecar["key"] == "single-haadf-x" and sidecar["frame"] == 0 and sidecar["binning"] == 1
    assert sidecar["pixel_size_m"] == pytest.approx(10e-12)
    assert load_sidecar(png, tmp_path / "elsewhere") is None  # not ours to read
    text = caption(sidecar)
    assert text == "HAADF · 8×8 px · 10 pm/px · field 10.2 nm · key single-haadf-x frame 1/3"


def test_an_rgb_png_decodes_to_the_same_colours() -> None:
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    rgb[1, 2] = (10, 200, 30)
    image = QImage.fromData(encode_png_rgb8(rgb))
    assert (image.width(), image.height()) == (4, 3)
    assert QColor(image.pixel(2, 1)).getRgb()[:3] == (10, 200, 30)
    with pytest.raises(ValueError):
        encode_png_rgb8(np.zeros((3, 4), dtype=np.uint8))


# -- `autoacem look` --------------------------------------------------------------


@pytest.fixture
def store_root(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "data"
    data = np.add.outer(np.arange(64.0), np.arange(64.0))
    frames = [Frame(data=data, metadata=_metadata()), Frame(data=data[::-1], metadata=_metadata())]
    key = DataStore(root).put_frames("single-haadf", frames, archival=True)
    return root, key


def test_look_lists_the_series_and_renders_one_for_claude(
    store_root, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, key = store_root
    monkeypatch.setenv("AUTOACEM_SESSION_FOLDER", str(root))  # as the console's Claude has it
    assert main(["look", "--list"]) == 0
    assert f"{key}  2 frame(s) of 64×64" in capsys.readouterr().out
    assert main(["look", key, "--frame", "-1"]) == 0
    path, line = capsys.readouterr().out.strip().splitlines()
    png = Path(path)
    assert png.parent == looks_dir(root) and png.is_file()
    assert line == f"HAADF · 64×64 px · 10 pm/px · field 10.2 nm · key {key} frame 2/2"
    assert load_sidecar(png, claude_dir(root))["source"] == "look"


def test_look_says_what_is_wrong(store_root, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    root, key = store_root
    monkeypatch.delenv("AUTOACEM_SESSION_FOLDER", raising=False)
    assert main(["look", key]) == 2
    assert "--session" in capsys.readouterr().err
    assert main(["look", key, "--frame", "5", "--session", str(root)]) == 1
    assert "outside 0..1" in capsys.readouterr().err
    assert main(["look", "no-such-key", "--session", str(root)]) == 1


# -- Claude's view ------------------------------------------------------------------


def test_claude_s_view_shows_the_newest_and_steps_through_the_rest(qtbot, tmp_path: Path) -> None:
    trusted = tmp_path / "claude"
    pane = ClaudeViewPane(trusted)
    qtbot.addWidget(pane)
    pane.resize(400, 300)
    pane.show()
    first = _png(tmp_path / "a.png", "#ff0000")
    rendered = render(np.arange(16.0).reshape(4, 4))
    looked = write_picture(
        trusted / "looks",
        "k-f2",
        rendered,
        frame_info(None, key="k", frame=2, count=4, shape=(4, 4)),
    )
    pane.add(first, "read", "2026-10-01T03:00:00+00:00")
    assert pane.current.image == first and not pane._open_key.isVisible()
    assert pane._caption.text().startswith("Claude read · a.png · ")
    pane.add(looked, "read")
    assert pane.current.image == looked and pane._open_key.isVisible()
    assert pane._position.text() == "2/2" and "key k frame 3/4" in pane._caption.text()
    asks: list[tuple[str, int]] = []
    pane.open_key_requested.connect(lambda key, frame: asks.append((key, frame)))
    pane._open_key.click()
    assert asks == [("k", 2)]
    pane._previous.click()
    assert pane.current.image == first and not pane._next.isHidden()
    first.unlink()
    pane.show_index(0)
    assert "no longer on disk" in pane._picture.text()
    pane.add(tmp_path / "quiet.png", "dropped", show=False)
    assert pane.current.image == first  # history, not news


def _panel(qtbot, tmp_path: Path):
    spawner = _Spawner()
    ctx = _context(tmp_path)
    panel = ClaudePanel(
        lambda: ctx,
        ClaudeConfig(cwd=tmp_path),
        view_factory=_FakeView,
        spawner=spawner,
        locate=lambda command: Path("/opt/claude"),
    )
    qtbot.addWidget(panel)
    panel.resize(900, 300)
    panel.show()
    return panel, spawner, ctx


def test_what_claude_reads_appears_beside_the_terminal(qtbot, tmp_path: Path) -> None:
    panel, spawner, ctx = _panel(qtbot, tmp_path)
    spool = views_dir(ctx.session_internal)
    assert panel.views_spool == spool
    old = record(spool, _png(tmp_path / "earlier.png"), "read")  # a previous console's
    panel.ensure_started()
    panel.view.come_up()
    assert spawner.processes[0].env[ENV_VIEWS] == str(spool)
    # What was already there is history: on hand, but nothing pops open.
    assert [p.image.name for p in panel.view_pane.pictures] == ["earlier.png"]
    assert panel.view_pane.isHidden() and old.is_file()
    seen: list[bool] = []
    panel.picture_seen.connect(lambda: seen.append(True))
    record(spool, _png(tmp_path / "fft.png", "#00ff00"), "read")  # what the hook does
    qtbot.waitUntil(lambda: len(panel.view_pane.pictures) == 2, timeout=5000)
    assert panel.view_pane.current.image.name == "fft.png" and seen == [True]
    assert panel.view_pane.isVisible() and panel._view_action.isChecked()
    panel._view_action.setChecked(False)
    assert panel.view_pane.isHidden()


def test_a_picture_sent_reaches_the_prompt_and_the_view(qtbot, tmp_path: Path) -> None:
    panel, spawner, _ = _panel(qtbot, tmp_path)
    picture = _png(tmp_path / "with space.png")
    panel.send_picture(picture, "from the console: HAADF · 64×64 px")
    view = panel.view
    assert panel.state == "starting" and view.pasted == []  # waits for the CLI
    view.come_up()
    spawner.processes[0].on_output("Welcome to Claude Code")
    qtbot.waitUntil(lambda: len(view.pasted) == 2, timeout=5000)
    quoted = f'"{picture}" ' if sys.platform == "win32" else f"'{picture}' "
    assert view.pasted == [quoted, "(from the console: HAADF · 64×64 px) "]
    assert panel.view_pane.current.image == picture and panel.view_pane.current.source == "sent"
    # Running: pasted at once.
    second = _png(tmp_path / "second.png")
    panel.send_picture(second)
    assert view.pasted[-1] == f"{second} "


def test_pictures_the_operator_drops_or_pastes_are_in_the_view(qtbot, tmp_path: Path) -> None:
    panel, spawner, ctx = _panel(qtbot, tmp_path)
    panel.ensure_started()
    panel.view.come_up()
    dropped = _png(tmp_path / "drop.png")
    panel.view.paths_dropped.emit([str(dropped), str(tmp_path / "notes.txt")])
    assert [p.source for p in panel.view_pane.pictures] == ["dropped"]
    image = QImage(16, 16, QImage.Format.Format_RGB32)
    image.fill(QColor("#123456"))
    QApplication.clipboard().setImage(image)
    panel.view.image_paste_requested.emit()
    assert spawner.processes[0].writes[-1] in ("\x16", "\x1bv")
    pasted = panel.view_pane.current
    assert (
        pasted.source == "pasted"
        and pasted.image.parent == claude_dir(ctx.session_internal) / "pasted"
    )
    assert QImage(str(pasted.image)).width() == 16


# -- ✻ on a window --------------------------------------------------------------------


def test_the_star_hands_claude_what_the_window_shows(qtbot, tmp_path: Path) -> None:
    from autoacem.qtui.console import ConsoleWindow

    config = SiteConfig(
        name="t", backend=TwinBackendConfig(seed=7), data=DataConfig(root=tmp_path / "d")
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        panel_widget = window._claude_panel
        spawner = _Spawner()
        panel_widget._view_factory = _FakeView  # no Chromium, no CLI
        panel_widget._spawner = spawner
        panel_widget._locate = lambda command: Path("/opt/claude")
        data = np.add.outer(np.arange(48.0), np.arange(64.0))
        key = window._datastore.put_frames(
            "single-haadf",
            [Frame(data=data, metadata=_metadata()) for _ in range(3)],
            archival=True,
        )
        window._show_key(key)
        target = window._current_workspace().selected_panel()
        target.image_panel._show_index(1)
        target.image_panel.set_display(colormap="viridis")
        target._claude_button.click()  # one click
        sent = sorted(sent_dir(window.session.internal).glob("*.png"))
        assert len(sent) == 1
        image = QImage(str(sent[0]))
        assert (image.width(), image.height()) == (64, 48)
        r, g, b, _ = QColor(image.pixel(0, 0)).getRgb()
        assert (r, g, b) != (0, 0, 0) and not (r == g == b)  # viridis, not gray
        sidecar = load_sidecar(sent[0], claude_dir(window.session.internal))
        assert sidecar["key"] == key and sidecar["frame"] == 1 and sidecar["colormap"] == "viridis"
        assert not window._claude_dock.isHidden()
        assert panel_widget.view_pane.current.image == sent[0]
        view = panel_widget.view
        view.come_up()
        spawner.processes[0].on_output("ready")
        qtbot.waitUntil(lambda: len(view.pasted) == 2, timeout=5000)
        assert view.pasted[0].strip().strip("'\"") == str(sent[0])
        assert f"key {key} frame 2/3" in view.pasted[1]
        # And back: the picture opens the stored frame itself, at that frame.
        before = len(window._current_workspace().panels())
        panel_widget.view_pane._open_key.click()
        opened = window._current_workspace().selected_panel()
        assert opened.shown_key == key and opened.image_panel.current_index == 1
        assert len(window._current_workspace().panels()) >= before
        # The verb menu offers it too.
        labels = [a.text() for a in window._verb_menu(key, panel=opened).actions()]
        assert labels[-1] == "Send to Claude"
    finally:
        window.close()


def test_a_window_with_nothing_in_it_has_nothing_to_send(qtbot, tmp_path: Path) -> None:
    from autoacem.qtui.console import ConsoleWindow

    config = SiteConfig(
        name="t", backend=TwinBackendConfig(seed=7), data=DataConfig(root=tmp_path / "d")
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        empty = window._current_workspace().panels()[0]
        assert window.send_to_claude(empty) is None
        assert "nothing to send" in window.statusBar().currentMessage()
        assert window._claude_panel.state == "idle"
    finally:
        window.close()


def test_spool_names_sort_by_time_across_processes(tmp_path: Path) -> None:
    spool = tmp_path / "v"
    names = []
    for _ in range(5):
        names.append(record(spool, tmp_path / "x.png", "read").name)
        time.sleep(0.001)
    assert names == sorted(names)


def test_a_picture_sent_where_claude_cannot_start_is_not_pasted_later(
    qtbot, tmp_path: Path
) -> None:
    found: list[Path | None] = [None]
    spawner = _Spawner()
    ctx = _context(tmp_path)
    panel = ClaudePanel(
        lambda: ctx,
        ClaudeConfig(cwd=tmp_path),
        view_factory=_FakeView,
        spawner=spawner,
        locate=lambda command: found[0],
    )
    qtbot.addWidget(panel)
    panel.send_picture(_png(tmp_path / "early.png"), "a note")
    panel.view.come_up()
    assert panel.state == "failed" and panel._pending_pastes == []
    found[0] = Path("/opt/claude")
    panel.view.typed.emit("\r")  # a new conversation, later
    spawner.processes[0].on_output("Welcome")
    qtbot.wait(PASTE_SETTLE_MS + 300)
    assert panel.view.pasted == []


def test_look_refuses_a_session_that_is_not_there(tmp_path: Path, capsys) -> None:
    assert main(["look", "--list", "--session", str(tmp_path / "typo")]) == 2
    assert "no such session folder" in capsys.readouterr().err
    assert not (tmp_path / "typo").exists()
