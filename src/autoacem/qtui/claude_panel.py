"""The console's Claude panel: Claude Code itself, in a dock (DESIGN §3.26).

A terminal in the console, like VS Code's, whose purpose is talking to Claude with
everything the terminal has (voice input above all), and which can come out of the
window as one of its own. So the panel runs the real ``claude`` CLI on a
pseudo-terminal (``autoacem.terminal``) and draws it with xterm.js
(``terminal_view``). Voice (``/voice``), slash commands, permission prompts,
``/resume``, image paste and every future CLI feature work because it *is* the
CLI. A chat widget over the Agent SDK would have to rebuild each one, and could
not have voice, which runs through the CLI's own sign-in.

Lifecycle: nothing starts until the panel is first shown (a console that never
opens it never pays for Chromium or a CLI). Hiding the dock keeps the
conversation running, as VS Code's panel does. When the CLI exits, Enter in the
terminal starts a new one. Closing the console ends it.

Beside the terminal is **Claude's view** (``claude_view``): every picture that
reaches Claude, newest shown. The panel fills it from the session's view spool
(``terminal.seen``): the Read hook writes there, and so does the panel for a
picture the operator sends, pastes or drops. The pane opens by itself when a new
picture arrives.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QSizePolicy,
    QSplitter,
    QStackedLayout,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..config import ClaudeConfig
from ..terminal.claude import ConsoleContext, build_launch, find_claude
from ..terminal.pty_process import PtyProcess, TerminalError, TerminalSize, spawn
from ..terminal.seen import is_image, read_spool, record
from ..terminal.views import claude_dir, pasted_dir, views_dir
from .claude_view import HISTORY_LIMIT, ClaudeViewPane
from .terminal_view import TerminalView, quote_path, terminal_unavailable_reason

#: VS Code's terminal key: show the panel, focus it, hide it once focused. On
#: macOS Qt reads "Ctrl" as Cmd, and Cmd+` cycles windows; "Meta" is the
#: physical Control key there, which is what VS Code uses too.
CLAUDE_SHORTCUT = "Meta+`" if sys.platform == "darwin" else "Ctrl+`"

#: What the CLI reads as "paste the clipboard's image" (Claude Code's
#: chat:imagePaste): Alt+V on Windows, where Ctrl+V belongs to the terminal,
#: Ctrl+V elsewhere. The CLI then reads the clipboard itself.
IMAGE_PASTE_KEY = "\x1bv" if sys.platform == "win32" else "\x16"

_DIM = "\x1b[2m"
_RED = "\x1b[31m"
_RESET = "\x1b[0m"
# ESC c: a full reset (screen, scrollback, modes) before a new conversation.
_RESET_TERMINAL = "\x1bc"

#: How often the view spool is looked at once Claude has started: one stat of
#: the folder, and a listing only when its mtime moved (or every
#: SPOOL_RELIST_S, in case a share does not move it).
SPOOL_POLL_MS = 500
SPOOL_RELIST_S = 10.0
#: A picture sent before the CLI is up waits until its output has been quiet
#: this long (its prompt drawn), then is pasted.
PASTE_SETTLE_MS = 800


class _Relay:
    """Carries the reader thread's callbacks into Qt, until the panel goes away.

    The pty's reader thread outlives nothing it calls into on purpose: after
    ``cut()`` a late chunk or the exit notice is dropped instead of being emitted
    on a signal whose C++ half the closing console has already destroyed.
    """

    def __init__(
        self, output: Callable[[str], None], exited: Callable[[_Relay, object], None]
    ) -> None:
        self._lock = threading.Lock()
        self._output: Callable[[str], None] | None = output
        self._exited: Callable[[_Relay, object], None] | None = exited

    def on_output(self, text: str) -> None:
        with self._lock:
            if self._output is not None:
                self._output(text)

    def on_exit(self, code: int | None) -> None:
        with self._lock:
            if self._exited is not None:
                self._exited(self, code)  # which relay: a retired one is ignored

    def cut(self) -> None:
        with self._lock:
            self._output = None
            self._exited = None


class ClaudePanel(QWidget):
    """A dockable terminal running Claude Code with the console's context."""

    #: The CLI is running.
    started = Signal()
    #: The CLI ended, with its exit code (``None`` when the OS would not say).
    exited = Signal(object)
    #: The pop-out button was pressed; the console owns the dock and decides.
    float_requested = Signal()
    #: "Open in workspace" on a picture of a stored frame: (key, frame index).
    open_key_requested = Signal(str, int)
    #: A new picture reached Claude's view.
    picture_seen = Signal()

    # Crossing from the pty's reader thread into the GUI thread (queued).
    _output_arrived = Signal(str)
    _exit_arrived = Signal(object, object)

    def __init__(
        self,
        context: Callable[[], ConsoleContext],
        config: ClaudeConfig | None = None,
        *,
        dark: bool = False,
        console_keys: Iterable[QKeySequence] = (),
        view_factory: Callable[..., TerminalView] | None = None,
        spawner: Callable[..., PtyProcess] = spawn,
        locate: Callable[..., Path | None] = find_claude,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("claudePanel")
        self._context = context
        self._config = config if config is not None else ClaudeConfig()
        self._dark = dark
        self._console_keys = list(console_keys)
        self._view_factory = view_factory or TerminalView
        self._spawner = spawner
        self._locate = locate
        self._view: TerminalView | None = None
        self._process: PtyProcess | None = None
        self._relay: _Relay | None = None
        self._pending_start: bool | None = None  # resume flag, waiting on the page
        self._state = "idle"  # idle | starting | running | exited | failed
        internal = Path(context().session_internal)
        self._internal = internal
        self._spool = views_dir(internal)
        self._spool_cursor = ""
        self._spool_stamp: int | None = None
        self._spool_listed = 0.0
        self._watching = False
        self._spool_timer = QTimer(self)
        self._spool_timer.setInterval(SPOOL_POLL_MS)
        self._spool_timer.timeout.connect(lambda: self.poll_views(force=False))
        self._pending_pastes: list[str] = []
        self._paste_timer = QTimer(self)
        self._paste_timer.setSingleShot(True)
        self._paste_timer.setInterval(PASTE_SETTLE_MS)
        self._paste_timer.timeout.connect(self._flush_pastes)
        self._output_arrived.connect(self._on_output)
        self._exit_arrived.connect(self._on_exit)

        self._toolbar = QToolBar("Claude", self)
        self._toolbar.setObjectName("claudeToolbar")
        self._new_action = QAction("New conversation", self)
        self._new_action.setToolTip("End this conversation and start Claude Code afresh")
        self._new_action.triggered.connect(lambda: self.start(resume=False))
        self._continue_action = QAction("Continue last", self)
        self._continue_action.setToolTip(
            "Restart Claude Code on the most recent conversation in this folder "
            "(claude --continue); /resume inside picks any other"
        )
        self._continue_action.triggered.connect(lambda: self.start(resume=True))
        self._stop_action = QAction("Stop", self)
        self._stop_action.setToolTip("End Claude Code")
        self._stop_action.triggered.connect(self.stop)
        self._float_action = QAction("Pop out", self)
        self._float_action.setToolTip("Move the terminal into a window of its own, or back")
        self._float_action.triggered.connect(self.float_requested)
        for action in (self._new_action, self._continue_action, self._stop_action):
            self._toolbar.addAction(action)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._toolbar.addWidget(spacer)
        self._status = QLabel("")
        self._status.setObjectName("dimLabel")
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._toolbar.addWidget(self._status)
        self._view_action = QAction("Claude's view", self)
        self._view_action.setCheckable(True)
        self._view_action.setToolTip(
            "Show or hide the pictures Claude has looked at (it opens by itself on a new one)"
        )
        self._toolbar.addAction(self._view_action)
        self._toolbar.addAction(self._float_action)

        self._placeholder = QLabel(
            "Claude Code starts here the first time this panel is shown.", self
        )
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setWordWrap(True)
        self._placeholder.setObjectName("dimLabel")
        self._stack = QStackedLayout()
        self._stack.addWidget(self._placeholder)
        terminal_side = QWidget()
        terminal_side.setLayout(self._stack)
        self._view_pane = ClaudeViewPane(claude_dir(internal))
        self._view_pane.open_key_requested.connect(self.open_key_requested)
        self._view_pane.hide()
        self._view_action.toggled.connect(self._view_pane.setVisible)
        self._body = QSplitter(Qt.Orientation.Horizontal)
        self._body.setChildrenCollapsible(False)
        self._body.addWidget(terminal_side)
        self._body.addWidget(self._view_pane)
        self._body.setStretchFactor(0, 3)
        self._body.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._toolbar)
        layout.addWidget(self._body, 1)
        self._sync_actions()

    # -- public surface -----------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def process(self) -> PtyProcess | None:
        return self._process

    @property
    def view(self) -> TerminalView | None:
        return self._view

    @property
    def view_pane(self) -> ClaudeViewPane:
        return self._view_pane

    @property
    def views_spool(self) -> Path:
        return self._spool

    def ensure_started(self) -> None:
        """Start Claude Code unless it already runs or has been started once."""
        if self._state == "idle":
            self.start(resume=False)

    def start(self, *, resume: bool = False) -> None:
        """(Re)start the CLI; ``resume`` continues the folder's last conversation."""
        self._end_process()
        if not self._ensure_view():
            return
        self._watch_views()
        self._state = "starting"
        self._sync_actions()
        assert self._view is not None
        if not self._view.is_ready:
            self._pending_start = resume  # _on_view_ready picks it up
            return
        self._spawn(resume)

    def stop(self) -> None:
        """End the CLI; its exit lands in the terminal like any other."""
        if self._process is not None and self._process.is_alive():
            self._process.terminate()

    def shutdown(self) -> None:
        """The console is closing: end the CLI and drop whatever it still says."""
        self._spool_timer.stop()
        self._paste_timer.stop()
        self._pending_pastes.clear()
        relay, self._relay = self._relay, None
        if relay is not None:
            relay.cut()
        if self._process is not None:
            try:
                self._process.terminate()
            finally:
                self._process = None
        if self._view is not None:
            self._view.shutdown()

    def focus_terminal(self) -> None:
        if self._view is not None:
            self._view.focus_terminal()

    def has_terminal_focus(self) -> bool:
        """Whether the keyboard is in the terminal right now (not merely last)."""
        focus = QApplication.focusWidget()
        return self._view is not None and focus is not None and self._view.isAncestorOf(focus)

    # -- Claude's view --------------------------------------------------------------

    def poll_views(self, *, force: bool = True) -> int:
        """Show what the spool holds that the pane has not; returns how many.

        The timer polls with ``force=False``: nothing is listed while the
        folder's mtime stands still, except a re-list every ``SPOOL_RELIST_S``.
        """
        now = time.monotonic()
        try:
            stamp: int | None = self._spool.stat().st_mtime_ns
        except OSError:
            stamp = None
        if not force and stamp == self._spool_stamp and now - self._spool_listed < SPOOL_RELIST_S:
            return 0
        self._spool_stamp = stamp
        self._spool_listed = now
        entries = read_spool(self._spool, self._spool_cursor)
        for name, entry in entries:
            self._spool_cursor = name
            self._view_pane.add(
                Path(entry["image"]), str(entry.get("source", "read")), str(entry.get("time", ""))
            )
        if entries:
            self._view_pane.show()
            self._view_action.setChecked(True)
            self.picture_seen.emit()
        return len(entries)

    def send_picture(self, image: Path, note: str = "") -> None:
        """Hand Claude a picture: into its view, and pasted into its prompt.

        The path is pasted alone, as a terminal pastes a dropped file, which is
        how Claude Code attaches an image; ``note`` follows as a second paste.
        With no CLI running one is started, and the pastes wait for its prompt.
        """
        self._watch_views()
        record(self._spool, Path(image), "sent")
        self.poll_views()
        self._pending_pastes.append(quote_path(str(image)) + " ")
        if note:
            self._pending_pastes.append(f"({note}) ")
        if self._state == "running" and self._view is not None and self._view.is_ready:
            self._flush_pastes()
        elif self._state != "starting":
            self.start()

    def _watch_views(self) -> None:
        """Begin following the spool; what it already holds is history, not news."""
        if self._watching:
            return
        self._watching = True
        entries = read_spool(self._spool)
        if entries:
            self._spool_cursor = entries[-1][0]
        for _name, entry in entries[-HISTORY_LIMIT:]:
            self._view_pane.add(
                Path(entry["image"]),
                str(entry.get("source", "read")),
                str(entry.get("time", "")),
                show=False,
            )
        if entries:
            self._view_pane.show_index(len(self._view_pane.pictures) - 1)
        self._spool_timer.start()

    def _flush_pastes(self) -> None:
        if not self._pending_pastes:
            return
        if self._state != "running" or self._view is None or not self._view.is_ready:
            return  # still starting: the next output re-arms the timer
        pastes, self._pending_pastes = self._pending_pastes, []
        for text in pastes:
            self._view.paste(text)
        self._view.focus_terminal()

    def _record_dropped(self, paths: list) -> None:
        pictures = [Path(p) for p in paths if is_image(Path(p))]
        if not pictures:
            return
        self._watch_views()
        for picture in pictures:
            record(self._spool, picture, "dropped")
        self.poll_views()

    def _record_clipboard_image(self) -> None:
        image = QGuiApplication.clipboard().image()
        if image.isNull():
            return
        folder = pasted_dir(self._internal)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"clipboard-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.png"
        if image.save(str(path), "PNG"):
            self._watch_views()
            record(self._spool, path, "pasted")
            self.poll_views()

    def set_floating(self, floating: bool) -> None:
        """The dock moved in or out of the console window: retitle the button."""
        self._float_action.setText("Dock" if floating else "Pop out")

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        if self._view is not None:
            self._view.set_theme(dark)

    # -- starting and ending --------------------------------------------------

    def _ensure_view(self) -> bool:
        if self._view is not None:
            return True
        reason = terminal_unavailable_reason() if self._view_factory is TerminalView else None
        if reason is not None:
            self._fail_without_view(reason)
            return False
        try:
            view = self._view_factory(dark=self._dark, console_keys=self._console_keys, parent=self)
        except Exception as exc:  # noqa: BLE001 — a broken QtWebEngine must not take the console
            self._fail_without_view(f"{type(exc).__name__}: {exc}")
            return False
        view.ready.connect(self._on_view_ready)
        view.typed.connect(self._on_typed)
        view.resized.connect(self._on_resized)
        view.image_paste_requested.connect(self._on_image_paste)
        view.paths_dropped.connect(self._record_dropped)
        self._view = view
        self._stack.addWidget(view)
        self._stack.setCurrentWidget(view)
        return True

    def _fail_without_view(self, reason: str) -> None:
        self._state = "failed"
        self._placeholder.setText(
            "The terminal cannot be drawn on this machine:\n"
            f"{reason}\n\n"
            "Claude Code itself still runs in any terminal: start `claude` from the "
            "repository folder."
        )
        self._stack.setCurrentWidget(self._placeholder)
        self._sync_actions()

    def _spawn(self, resume: bool) -> None:
        assert self._view is not None
        executable = self._locate(self._config.command)
        if executable is None:
            wanted = self._config.command or "claude"
            self._fail_in_terminal(
                f"Claude Code was not found ({wanted!r} is not on PATH or in the usual "
                "install locations).\r\nInstall it (https://claude.com/claude-code) or set "
                "claude.command in the site config to the CLI's full path, then press Enter."
            )
            return
        try:
            launch = build_launch(
                executable,
                self._context(),
                extra_args=self._config.args,
                cwd=self._config.cwd,
                resume=resume,
            )
            relay = _Relay(self._output_arrived.emit, self._exit_arrived.emit)
            process = self._spawner(
                launch.argv,
                cwd=launch.cwd,
                env=launch.env,
                size=self._view.terminal_size,
                on_output=relay.on_output,
                on_exit=relay.on_exit,
            )
        except (TerminalError, OSError) as exc:
            self._fail_in_terminal(
                f"Claude Code could not start: {exc}\r\nPress Enter to try again."
            )
            return
        self._view.write(_RESET_TERMINAL)
        self._relay = relay
        self._process = process
        self._state = "running"
        self._status.setText(f"claude · {launch.cwd}")
        self._sync_actions()
        self.started.emit()
        self._view.focus_terminal()

    def _fail_in_terminal(self, message: str) -> None:
        assert self._view is not None
        self._pending_pastes.clear()  # meant for a conversation that never began
        self._view.write(f"{_RED}{message}{_RESET}\r\n")
        self._state = "failed"
        self._status.setText("not running")
        self._sync_actions()

    def _end_process(self) -> None:
        """Retire the current CLI without letting its exit notice land later."""
        self._pending_start = None
        relay, self._relay = self._relay, None
        if relay is not None:
            relay.cut()
        process, self._process = self._process, None
        if process is not None and process.is_alive():
            process.terminate()

    # -- view and process events --------------------------------------------------

    def _on_view_ready(self, cols: int, rows: int) -> None:
        if self._pending_start is not None:
            resume, self._pending_start = self._pending_start, None
            self._spawn(resume)

    def _on_typed(self, data: str) -> None:
        if self._process is not None and self._process.is_alive():
            self._process.write(data)
        elif self._state in ("exited", "failed") and "\r" in data:
            self.start(resume=False)

    def _on_resized(self, cols: int, rows: int) -> None:
        if self._process is not None:
            self._process.resize(TerminalSize(cols, rows))

    def _on_image_paste(self) -> None:
        if self._process is not None and self._process.is_alive():
            self._record_clipboard_image()
            self._process.write(IMAGE_PASTE_KEY)

    def _on_output(self, text: str) -> None:
        if self._view is not None:
            self._view.write(text)
        if self._pending_pastes:
            self._paste_timer.start()  # restarts: paste once the output settles

    def _on_exit(self, relay: object, code: object) -> None:
        if relay is not self._relay:
            return  # a retired process; a newer one owns the terminal now
        self._pending_pastes.clear()
        self._relay = None
        self._process = None
        self._state = "exited"
        shown = "unknown" if code is None else str(code)
        self._status.setText(f"exited ({shown})")
        if self._view is not None:
            self._view.write(
                f"\r\n{_DIM}[Claude Code exited with code {shown}. "
                f"Press Enter for a new conversation.]{_RESET}\r\n"
            )
        self._sync_actions()
        self.exited.emit(code)

    def _sync_actions(self) -> None:
        running = self._state in ("starting", "running")
        can_start = self._state != "failed" or self._view is not None
        self._new_action.setEnabled(can_start)
        self._continue_action.setEnabled(can_start)
        self._stop_action.setEnabled(running)


__all__ = ["CLAUDE_SHORTCUT", "IMAGE_PASTE_KEY", "ClaudePanel"]
