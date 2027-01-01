"""The console's Claude panel (DESIGN §3.26): the pty, the launch, the panel, the dock.

Nothing here talks to Anthropic. The pty tests run small Python children, the
panel tests a fake terminal and a fake process, and the console test a fake
``claude`` script that reports what it was started with and echoes keys. The
real-terminal tests draw xterm.js in QtWebEngine and are skipped where it cannot
load.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QWidget

from autoacem.config import ClaudeConfig, DataConfig, SiteConfig, TwinBackendConfig, load_config
from autoacem.qtui.claude_panel import CLAUDE_SHORTCUT, IMAGE_PASTE_KEY, ClaudePanel
from autoacem.qtui.terminal_view import quote_path, terminal_unavailable_reason, xterm_theme
from autoacem.terminal.claude import (
    CONTEXT_DIR,
    CONTEXT_NAME,
    ENV_CONFIG,
    ENV_SESSION_DOOR,
    ENV_SESSION_FOLDER,
    ConsoleContext,
    build_launch,
    find_claude,
    find_repository_root,
    render_context,
)
from autoacem.terminal.pty_process import (
    TerminalError,
    TerminalSize,
    spawn,
    windows_command_line,
)
from autoacem.terminal.seen import ENV_VIEWS
from autoacem.terminal.views import views_dir

#: The physical Control key as Qt names it here: on macOS Qt's "Control" is Cmd.
_CTRL = (
    Qt.KeyboardModifier.MetaModifier
    if sys.platform == "darwin"
    else Qt.KeyboardModifier.ControlModifier
)

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX pty; Windows uses ConPTY")
needs_webengine = pytest.mark.skipif(
    terminal_unavailable_reason() is not None, reason=f"{terminal_unavailable_reason()}"
)


class _Collector:
    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.codes: list[int | None] = []
        self.done = threading.Event()

    def output(self, text: str) -> None:
        self.chunks.append(text)

    def exit(self, code: int | None) -> None:
        self.codes.append(code)
        self.done.set()

    @property
    def text(self) -> str:
        return "".join(self.chunks)

    def wait_for(self, needle: str, timeout: float = 10.0) -> str:
        deadline = time.monotonic() + timeout
        while needle not in self.text:
            if time.monotonic() > deadline:
                raise AssertionError(f"{needle!r} never arrived; got {self.text!r}")
            time.sleep(0.02)
        return self.text


_SIZE = TerminalSize(100, 30)


def _python(source: str, collector: _Collector, size: TerminalSize = _SIZE):
    return spawn(
        [sys.executable, "-c", textwrap.dedent(source)],
        cwd=None,
        env=dict(os.environ),
        size=size,
        on_output=collector.output,
        on_exit=collector.exit,
    )


# -- the pseudo-terminal -----------------------------------------------------------


@posix_only
def test_the_child_sees_a_controlling_terminal_of_the_given_size_and_hears_resizes() -> None:
    got = _Collector()
    process = _python(
        """
        import os, shutil, signal, sys, time
        size = shutil.get_terminal_size()
        print("tty", os.isatty(0), "ctty", os.tcgetpgrp(0) == os.getpgrp(),
              "size", size.columns, size.lines, flush=True)
        signal.signal(signal.SIGWINCH,
                      lambda *_: print("winch", *shutil.get_terminal_size(), flush=True))
        for _ in range(200):
            time.sleep(0.02)
        """,
        got,
    )
    got.wait_for("size 100 30")
    assert "tty True ctty True" in got.text
    process.resize(TerminalSize(132, 41))
    got.wait_for("winch 132 41")
    process.terminate()
    assert process.wait(5) and not process.is_alive()


@posix_only
def test_keys_reach_the_child_and_a_code_point_split_across_reads_arrives_whole() -> None:
    got = _Collector()
    process = _python(
        """
        import os, sys, time, tty
        tty.setraw(0)
        os.write(1, b"ready\\r\\n")
        while True:
            ch = os.read(0, 1)
            if ch == b"q":
                break
            os.write(1, b"<" + ch + b">")
        for byte in "한글".encode():  # one byte per read on the console side
            os.write(1, bytes([byte]))
            time.sleep(0.05)
        sys.exit(3)
        """,
        got,
    )
    got.wait_for("ready")
    process.write("ab")
    got.wait_for("<a><b>")
    process.write("q")
    assert got.done.wait(10)
    assert got.text.endswith("한글") and "\ufffd" not in got.text
    assert got.codes == [3] and process.exit_code == 3


@posix_only
def test_terminate_hangs_up_the_whole_session_and_reports_once() -> None:
    got = _Collector()
    process = _python(
        """
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        print("grandchild", child.pid, flush=True)
        time.sleep(60)
        """,
        got,
    )
    text = got.wait_for("grandchild ")
    grandchild = int(text.split("grandchild ")[1].split()[0])
    process.terminate()
    assert process.wait(5)
    assert got.codes == [process.exit_code] and process.exit_code is not None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the grandchild outlived the hang-up")
    process.write("ignored once exited")  # no raise, no effect


@posix_only
def test_a_program_that_is_not_there_says_so_in_the_terminal() -> None:
    got = _Collector()
    spawn(
        ["/nonexistent/claude"],
        cwd=None,
        env=dict(os.environ),
        size=TerminalSize(80, 24),
        on_output=got.output,
        on_exit=got.exit,
    )
    assert got.done.wait(10)
    assert "cannot start /nonexistent/claude" in got.text and got.codes == [127]


# ConPTY: the Windows code path (``-k conpty`` runs it on a Windows machine).
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="ConPTY is Windows only")


@windows_only
def test_conpty_runs_a_child_at_the_given_size_and_reports_its_exit() -> None:
    got = _Collector()
    _python(
        """
        import shutil, sys
        size = shutil.get_terminal_size()
        print("size", size.columns, size.lines, flush=True)
        print("한글", flush=True)
        sys.exit(3)
        """,
        got,
    )
    assert got.done.wait(60), got.text
    assert "size 100 30" in got.text and "한글" in got.text
    assert got.codes == [3]


@windows_only
def test_conpty_carries_keys_and_resizes_and_terminate_ends_the_child() -> None:
    got = _Collector()
    process = _python(
        """
        import shutil, sys, time
        print("ready", flush=True)
        line = sys.stdin.readline()
        print("got", line.strip()[::-1], flush=True)  # reversed: not the echo
        last = shutil.get_terminal_size()
        for _ in range(600):
            now = shutil.get_terminal_size()
            if now != last:
                print("now", now.columns, now.lines, flush=True)
                last = now
            time.sleep(0.05)
        """,
        got,
    )
    got.wait_for("ready", 60)
    process.write("abc\r")
    got.wait_for("got cba", 30)
    process.resize(TerminalSize(120, 40))
    got.wait_for("now 120 40", 30)
    process.terminate()
    assert process.wait(15) and not process.is_alive()


@windows_only
def test_conpty_runs_an_npm_style_cmd_shim_through_cmd(tmp_path: Path) -> None:
    shim = tmp_path / "with space" / "claude.cmd"
    shim.parent.mkdir()
    shim.write_text("@echo off\r\necho shim got %1\r\n", encoding="utf-8")
    got = _Collector()
    spawn(
        [str(shim), "--continue"],
        cwd=tmp_path,
        env=dict(os.environ),
        size=TerminalSize(100, 30),
        on_output=got.output,
        on_exit=got.exit,
    )
    assert got.done.wait(60), got.text
    assert "shim got --continue" in got.text and got.codes == [0]


def test_an_empty_command_is_refused() -> None:
    with pytest.raises(TerminalError):
        spawn([], cwd=None, env={}, size=TerminalSize(80, 24), on_output=print, on_exit=print)


def test_a_collapsed_panel_is_still_one_cell() -> None:
    assert TerminalSize(0, -3).clamped() == TerminalSize(1, 1)


def test_the_windows_command_line_quotes_and_routes_batch_shims_through_cmd() -> None:
    exe = r"C:\Program Files\Claude\bin\claude.exe"
    assert windows_command_line([exe, "--add-dir", r"D:\a b"]) == (
        r'"C:\Program Files\Claude\bin\claude.exe" --add-dir "D:\a b"'
    )
    shim = r"C:\npm\claude.cmd"
    assert windows_command_line([shim, "--continue"]) == (
        r'cmd.exe /d /s /c "C:\npm\claude.cmd --continue"'
    )


# -- what to run --------------------------------------------------------------------


def _context(tmp_path: Path, *, door: bool = True) -> ConsoleContext:
    folder = tmp_path / "session"
    internal = folder / ".autoacem"
    internal.mkdir(parents=True)
    return ConsoleContext(
        site="dev-twin",
        backend="twin",
        config_path=tmp_path / "twin.yaml",
        session_name="MoS2 vacancies",
        operator="ada",
        session_folder=folder,
        session_internal=internal,
        session_door=(folder / "MoS2 vacancies.acem") if door else None,
        console_pid=4242,
    )


def _executable(path: Path, body: str = "#!/bin/sh\necho hi\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@posix_only
def test_the_cli_is_found_by_config_then_path_then_install_location(tmp_path: Path) -> None:
    on_path = _executable(tmp_path / "bin" / "claude")
    installed = _executable(tmp_path / "home" / ".local" / "bin" / "claude")
    explicit = _executable(tmp_path / "elsewhere" / "my-claude")
    env = {"PATH": str(tmp_path / "bin"), "HOME": str(tmp_path / "home")}
    assert find_claude(str(explicit), env) == explicit
    assert find_claude("claude", env) == on_path
    assert find_claude(None, env) == on_path
    assert find_claude(None, {"PATH": str(tmp_path / "empty"), "HOME": env["HOME"]}) == installed
    assert find_claude(None, {"PATH": "", "HOME": str(tmp_path / "nobody")}) is None
    assert find_claude("not-a-claude", env) is None


def test_the_launch_tells_claude_where_it_is_and_writes_that_down(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    workdir = tmp_path / "checkout"
    workdir.mkdir()
    launch = build_launch(
        Path("/opt/claude"),
        ctx,
        extra_args=("--model", "opus"),
        cwd=workdir,
        base_env={"PATH": "/bin", "TERM_PROGRAM": "vscode", "TERM_PROGRAM_VERSION": "1.99"},
        python="/venv/bin/python",
    )
    context_file = ctx.session_internal / CONTEXT_DIR / CONTEXT_NAME
    settings_file = ctx.session_internal / CONTEXT_DIR / "settings.json"
    assert launch.context_file == context_file and context_file.is_file()
    assert launch.settings_file == settings_file and settings_file.is_file()
    assert launch.argv == (
        str(Path("/opt/claude")),  # the located Path, in this platform's spelling
        "--append-system-prompt-file",
        str(context_file),
        "--settings",
        str(settings_file),
        "--add-dir",
        str(ctx.session_folder),
        "--model",
        "opus",
    )
    # The Read hook that reports pictures, and where it reports them.
    (hook,) = json.loads(settings_file.read_text(encoding="utf-8"))["hooks"]["PostToolUse"]
    assert hook["matcher"] == "Read"
    assert hook["hooks"][0]["command"] == "/venv/bin/python -m autoacem.terminal.seen"
    assert launch.env[ENV_VIEWS] == str(views_dir(ctx.session_internal)) == str(launch.views_dir)
    assert "/venv/bin/python -m autoacem look" in context_file.read_text(encoding="utf-8")
    assert launch.cwd == workdir
    env = launch.env
    assert env["TERM"] == "xterm-256color" and env["COLORTERM"] == "truecolor"
    assert env["TERM_PROGRAM"] == "AutoACEM" and "TERM_PROGRAM_VERSION" not in env
    assert env[ENV_SESSION_FOLDER] == str(ctx.session_folder)
    assert env[ENV_SESSION_DOOR] == str(ctx.session_door)
    assert env[ENV_CONFIG] == str(ctx.config_path)
    note = context_file.read_text(encoding="utf-8")
    assert "MoS2 vacancies" in note and "twin" in note and "pid 4242" in note
    assert "single writer of instrument state" in note


def test_resume_continues_and_a_session_inside_the_workdir_needs_no_add_dir(tmp_path: Path) -> None:
    ctx = _context(tmp_path, door=False)
    launch = build_launch(
        Path("claude"),
        ctx,
        cwd=ctx.session_folder,
        resume=True,
        base_env={ENV_SESSION_DOOR: "stale", ENV_CONFIG: "stale"},
    )
    assert "--add-dir" not in launch.argv and launch.argv[-1] == "--continue"
    assert ENV_SESSION_DOOR not in launch.env  # a scratch session has no door
    assert "scratch session" in render_context(ctx)


def test_by_default_claude_runs_in_this_checkout_so_it_reads_claude_md() -> None:
    root = find_repository_root()
    assert root is not None and (root / "CLAUDE.md").is_file()
    assert find_repository_root(Path("/")) is None


def test_the_site_config_takes_a_claude_block_and_needs_none(tmp_path: Path) -> None:
    assert SiteConfig(name="t", backend=TwinBackendConfig()).claude == ClaudeConfig()
    path = tmp_path / "site.yaml"
    path.write_text(
        "name: t\nbackend:\n  kind: twin\nclaude:\n  command: /opt/claude\n"
        "  args: [--model, opus]\n",
        encoding="utf-8",
    )
    claude = load_config(path).claude
    assert claude.command == "/opt/claude" and claude.args == ("--model", "opus")


def test_a_dropped_path_is_quoted_only_when_it_must_be() -> None:
    assert quote_path("/data/a.png") == "/data/a.png"
    if sys.platform == "win32":
        assert quote_path(r"C:\My Data\a.png") == r'"C:\My Data\a.png"'
    else:
        assert quote_path("/my data/a.png") == "'/my data/a.png'"
        assert quote_path("/it's/a b") == "'/it'\\''s/a b'"


def test_the_terminal_follows_the_console_palette() -> None:
    light, dark = xterm_theme(False), xterm_theme(True)
    assert light["background"] == "#ffffff" and dark["background"] == "#2b2b2b"
    assert light["red"] and dark["brightWhite"]


# -- the panel, on a fake terminal and a fake process -----------------------------------


class _FakeView(QWidget):
    ready = Signal(int, int)
    typed = Signal(str)
    resized = Signal(int, int)
    image_paste_requested = Signal()
    paths_dropped = Signal(list)

    def __init__(self, *, dark: bool = False, console_keys=(), parent=None) -> None:
        super().__init__(parent)
        self.is_ready = False
        self.terminal_size = TerminalSize(120, 30)
        self.written: list[str] = []
        self.pasted: list[str] = []
        self.focused = 0
        self.dark = dark
        self.console_keys = list(console_keys)

    def write(self, text: str) -> None:
        self.written.append(text)

    def paste(self, text: str) -> None:
        self.pasted.append(text)

    @property
    def text(self) -> str:
        return "".join(self.written)

    def focus_terminal(self) -> None:
        self.focused += 1

    def set_theme(self, dark: bool) -> None:
        self.dark = dark

    def shutdown(self) -> None:
        pass

    def come_up(self) -> None:
        self.is_ready = True
        self.ready.emit(self.terminal_size.cols, self.terminal_size.rows)


class _FakeProcess:
    def __init__(self, argv, *, cwd, env, size, on_output, on_exit) -> None:
        self.argv, self.cwd, self.env, self.size = list(argv), cwd, env, size
        self.on_output, self.on_exit = on_output, on_exit
        self.writes: list[str] = []
        self.sizes: list[TerminalSize] = []
        self.alive = True
        self.terminated = False

    def is_alive(self) -> bool:
        return self.alive

    def write(self, text: str) -> None:
        self.writes.append(text)

    def resize(self, size: TerminalSize) -> None:
        self.sizes.append(size)

    def terminate(self) -> None:
        self.terminated = True
        self.exit(-1)

    def exit(self, code: int | None) -> None:
        # What the reader thread does: notify, then be dead.
        if self.alive:
            self.alive = False
            self.on_exit(code)


class _Spawner:
    def __init__(self) -> None:
        self.processes: list[_FakeProcess] = []

    def __call__(self, argv, **kwargs) -> _FakeProcess:
        process = _FakeProcess(argv, **kwargs)
        self.processes.append(process)
        return process


def _panel(qtbot, tmp_path: Path, *, locate=lambda command: Path("/opt/claude"), **kwargs):
    spawner = _Spawner()
    ctx = _context(tmp_path)
    panel = ClaudePanel(
        lambda: ctx,
        ClaudeConfig(args=("--model", "opus"), cwd=tmp_path),
        view_factory=_FakeView,
        spawner=spawner,
        locate=locate,
        console_keys=[QKeySequence(CLAUDE_SHORTCUT)],
        **kwargs,
    )
    qtbot.addWidget(panel)
    return panel, spawner


def test_the_panel_starts_claude_only_once_the_terminal_has_measured_itself(
    qtbot, tmp_path: Path
) -> None:
    panel, spawner = _panel(qtbot, tmp_path)
    assert panel.state == "idle" and panel.view is None  # nothing until first shown
    panel.ensure_started()
    view = panel.view
    assert isinstance(view, _FakeView) and view.console_keys == [QKeySequence(CLAUDE_SHORTCUT)]
    assert panel.state == "starting" and spawner.processes == []
    view.come_up()
    (process,) = spawner.processes
    assert panel.state == "running" and process.size == TerminalSize(120, 30)
    assert process.argv[0] == str(Path("/opt/claude")) and process.argv[-2:] == ["--model", "opus"]
    assert process.cwd == tmp_path and process.env["TERM"] == "xterm-256color"
    panel.ensure_started()  # idempotent while it runs
    assert len(spawner.processes) == 1 and view.focused >= 1


def test_keys_resizes_and_image_paste_go_to_the_cli_and_its_output_to_the_terminal(
    qtbot, tmp_path: Path
) -> None:
    panel, spawner = _panel(qtbot, tmp_path)
    panel.ensure_started()
    view = panel.view
    view.come_up()
    (process,) = spawner.processes
    view.typed.emit("/voice\r")
    view.resized.emit(90, 20)
    view.image_paste_requested.emit()
    assert process.writes == ["/voice\r", IMAGE_PASTE_KEY]
    assert process.sizes == [TerminalSize(90, 20)]
    process.on_output("╭─ Claude Code ─╮")  # from the reader thread: queued into Qt
    qtbot.waitUntil(lambda: "Claude Code" in view.text)


def test_an_exit_says_so_and_enter_starts_a_new_conversation(qtbot, tmp_path: Path) -> None:
    panel, spawner = _panel(qtbot, tmp_path)
    panel.ensure_started()
    view = panel.view
    view.come_up()
    exits: list[object] = []
    panel.exited.connect(exits.append)
    spawner.processes[0].exit(0)
    qtbot.waitUntil(lambda: panel.state == "exited")
    assert exits == [0] and "exited with code 0" in view.text
    view.typed.emit("x")  # nothing to type into; ignored
    assert len(spawner.processes) == 1
    view.typed.emit("\r")
    assert len(spawner.processes) == 2 and panel.state == "running"


def test_a_new_conversation_retires_the_old_cli_whose_late_exit_changes_nothing(
    qtbot, tmp_path: Path
) -> None:
    panel, spawner = _panel(qtbot, tmp_path)
    panel.ensure_started()
    panel.view.come_up()
    first = spawner.processes[0]
    panel._continue_action.trigger()
    assert first.terminated and len(spawner.processes) == 2
    second = spawner.processes[1]
    assert "--continue" in second.argv
    qtbot.wait(20)
    assert panel.state == "running" and panel.process is second


def test_stop_ends_the_cli_and_shutdown_cuts_it_loose(qtbot, tmp_path: Path) -> None:
    panel, spawner = _panel(qtbot, tmp_path)
    panel.ensure_started()
    panel.view.come_up()
    panel.stop()
    qtbot.waitUntil(lambda: panel.state == "exited")
    panel.start()
    live = spawner.processes[-1]
    panel.shutdown()
    assert live.terminated and panel.process is None
    qtbot.wait(20)
    assert panel.state == "running"  # its exit was cut off, not reported into a closing window


def test_no_cli_on_this_machine_is_said_in_the_terminal_and_enter_retries(
    qtbot, tmp_path: Path
) -> None:
    found: list[Path | None] = [None]
    panel, spawner = _panel(qtbot, tmp_path, locate=lambda command: found[0])
    panel.ensure_started()
    view = panel.view
    view.come_up()
    assert panel.state == "failed" and spawner.processes == []
    assert "Claude Code was not found" in view.text and "claude.command" in view.text
    found[0] = Path("/opt/claude")
    view.typed.emit("\r")
    assert panel.state == "running" and len(spawner.processes) == 1


def test_a_terminal_that_cannot_be_drawn_leaves_a_reason_not_a_broken_console(
    qtbot, tmp_path: Path
) -> None:
    def broken(**kwargs):
        raise RuntimeError("QtWebEngine is not available (no libnss3)")

    panel, spawner = _panel(qtbot, tmp_path)
    panel._view_factory = broken
    panel.ensure_started()
    assert panel.state == "failed" and panel.view is None and spawner.processes == []
    assert "no libnss3" in panel._placeholder.text()


def test_the_pop_out_button_asks_and_follows_the_dock(qtbot, tmp_path: Path) -> None:
    panel, _ = _panel(qtbot, tmp_path)
    asks: list[bool] = []
    panel.float_requested.connect(lambda: asks.append(True))
    panel._float_action.trigger()
    assert asks == [True]
    panel.set_floating(True)
    assert panel._float_action.text() == "Dock"
    panel.set_floating(False)
    assert panel._float_action.text() == "Pop out"


# -- the real terminal -------------------------------------------------------------------


def _destroy(qtbot, widget: QWidget) -> None:
    """Delete a widget holding a web page now, not at interpreter exit.

    pytest-qt's teardown only schedules the delete, and a page still alive when
    QtWebEngine shuts down makes it warn "Expect troubles!" on the way out. So
    these tests own their widgets instead of handing them to ``qtbot.addWidget``.
    """
    import shiboken6

    shiboken6.delete(widget)
    qtbot.wait(10)


def _page_text(qtbot, view) -> str:
    box: list[str] = []
    view.run_javascript("window.autoacemTerminal.text()", box.append)
    qtbot.waitUntil(lambda: bool(box), timeout=5000)
    return box[0]


def _wait_for_text(qtbot, view, needle: str, timeout: float = 10.0) -> str:
    """Poll what the terminal shows until ``needle`` is in it."""
    deadline = time.monotonic() + timeout
    seen = ""
    while time.monotonic() < deadline:
        seen = _page_text(qtbot, view)
        if needle in seen:
            return seen
        qtbot.wait(50)
    raise AssertionError(f"{needle!r} never appeared in the terminal; it shows {seen!r}")


@needs_webengine
def test_the_terminal_draws_what_it_is_given_and_reports_what_is_typed(qtbot) -> None:
    from autoacem.qtui.terminal_view import TerminalView

    view = TerminalView(console_keys=[QKeySequence(CLAUDE_SHORTCUT)])
    view.resize(700, 300)
    view.show()
    try:
        _type_into_a_real_terminal(qtbot, view)
    finally:
        view.shutdown()
        _destroy(qtbot, view)


def _type_into_a_real_terminal(qtbot, view) -> None:
    from PySide6.QtTest import QTest

    qtbot.waitUntil(lambda: view.is_ready, timeout=20000)
    assert view.terminal_size.cols > 20 and view.terminal_size.rows > 5
    view.write("\x1b[1;34mhello\x1b[0m 한글\r\n$ ")
    _wait_for_text(qtbot, view, "hello 한글")
    typed: list[str] = []
    view.typed.connect(typed.append)
    view.focus_terminal()
    qtbot.waitUntil(lambda: QApplication.focusWidget() is not None, timeout=5000)
    target = QApplication.focusWidget()
    QTest.keyClicks(target, "ab")
    QTest.keyClick(target, Qt.Key.Key_W, _CTRL)
    QTest.keyClick(target, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    qtbot.waitUntil(lambda: "".join(typed) == "ab\x17\n", timeout=5000)
    # OSC 52: the CLI's "c to copy" lands on the system clipboard; a query does not.
    QApplication.clipboard().setText("before")
    view.write("\x1b]52;c;7ZWc6riAIGNvcGllZA==\x07")  # base64 of "한글 copied"
    qtbot.waitUntil(lambda: QApplication.clipboard().text() == "한글 copied", timeout=5000)
    view.write("\x1b]52;c;?\x07")
    qtbot.wait(100)
    assert QApplication.clipboard().text() == "한글 copied"


@posix_only
@needs_webengine
def test_the_console_docks_claude_code_beside_the_log(qtbot, tmp_path: Path) -> None:
    from autoacem.qtui.console import ConsoleWindow

    report = tmp_path / "started.txt"
    fake = _executable(
        tmp_path / "bin" / "claude",
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json, os, sys, tty
            with open({str(report)!r}, "w", encoding="utf-8") as fh:
                folder = os.environ.get("AUTOACEM_SESSION_FOLDER")
                json.dump([sys.argv[1:], os.getcwd(), folder], fh)
            tty.setraw(0)
            os.write(1, b"fake claude ready\\r\\n")
            while True:
                ch = os.read(0, 1)
                if not ch:
                    break
                os.write(1, b"[" + ch + b"]")
            """
        ),
    )
    config = SiteConfig(
        name="t",
        backend=TwinBackendConfig(seed=7),
        data=DataConfig(root=tmp_path / "d"),
        claude=ClaudeConfig(command=str(fake)),
    )
    window = ConsoleWindow(config)
    try:
        _drive_the_docked_claude(qtbot, window, report)
    finally:
        if window.isVisible():
            window.close()
        _destroy(qtbot, window)


def _drive_the_docked_claude(qtbot, window, report: Path) -> None:
    from PySide6.QtTest import QTest

    window.resize(1200, 800)
    window.show()
    panel = window._claude_panel
    assert window._claude_dock.isHidden() and panel.state == "idle"
    window._claude_action.trigger()
    qtbot.waitUntil(lambda: panel.state == "running", timeout=20000)
    qtbot.waitUntil(report.is_file, timeout=10000)
    argv, cwd, folder = json.loads(report.read_text(encoding="utf-8"))
    assert argv[0] == "--append-system-prompt-file"
    assert Path(argv[1]).is_file() and Path(argv[1]).is_relative_to(window.session.internal)
    assert Path(cwd) == find_repository_root()
    assert Path(folder) == window.session.folder.resolve()
    view = panel.view
    _wait_for_text(qtbot, view, "fake claude ready")
    qtbot.waitUntil(panel.has_terminal_focus, timeout=5000)
    target = QApplication.focusWidget()
    panels = len(window._current_workspace().panels())
    QTest.keyClicks(target, "hi")
    QTest.keyClick(target, Qt.Key.Key_W, _CTRL)
    # The fake echoes each byte in brackets; ^W (0x17) draws as nothing between them.
    _wait_for_text(qtbot, view, "[h][i][]")
    assert len(window._current_workspace().panels()) == panels  # Ctrl+W stayed in the terminal
    # Beside the log, as VS Code keeps its terminal beside Output: one tab group.
    window._toggle_log_drawer()
    assert window.tabifiedDockWidgets(window._log_dock) == [window._claude_dock]
    window._claude_action.trigger()  # brings the Claude tab to the front and focuses it
    qtbot.waitUntil(panel.has_terminal_focus, timeout=5000)
    target = QApplication.focusWidget()
    # Ctrl+` with the terminal focused hides it; the conversation keeps running.
    QTest.keyClick(target, Qt.Key.Key_QuoteLeft, _CTRL)
    assert window._claude_dock.isHidden() and panel.process.is_alive()
    process = panel.process
    window.close()
    assert process.wait(5) and not process.is_alive()


def test_the_log_strip_has_a_handle_for_claude(qtbot) -> None:
    from autoacem.qtui.panels.status_strip import LogStrip

    strip = LogStrip()
    qtbot.addWidget(strip)
    asks: list[bool] = []
    strip.claude_requested.connect(lambda: asks.append(True))
    strip._claude_handle.click()
    assert asks == [True]
    strip.set_claude_open(True)
    assert strip._claude_handle.text() == "▾ Claude"


def test_a_cut_relay_carries_nothing_more() -> None:
    # The relay is the only bridge from a reader thread into Qt; once the panel
    # cuts it, a late chunk or exit lands nowhere instead of on a dead QObject.
    from autoacem.qtui.claude_panel import _Relay

    seen: list[object] = []
    relay = _Relay(seen.append, lambda r, code: seen.append(("exit", code)))
    relay.on_output("a")
    relay.on_exit(0)
    relay.cut()
    relay.on_output("b")
    relay.on_exit(1)
    assert seen == ["a", ("exit", 0)]
