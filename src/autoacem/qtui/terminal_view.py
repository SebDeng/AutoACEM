"""The terminal surface of the Claude panel: xterm.js in a QWebEngineView (DESIGN §3.26).

VS Code's integrated terminal is xterm.js over a pty. This is the same pairing, so the
CLI gets a terminal it already knows (colours, cursor addressing, bracketed paste,
OSC 8 links, IME composition) instead of one rebuilt here. The view knows nothing of
processes: it draws what it is given and reports what the operator types.

The page and xterm.js are vendored under ``terminal_assets/`` (see VENDORED.md there),
so the console never needs the network to draw a terminal. QtWebEngine is imported
only when a view is built, and a machine without it gets a reason instead of a
console that will not start (``terminal_unavailable_reason``).

Two pieces of Qt plumbing exist because a terminal is not a web page:

- **Shortcuts.** The console binds Ctrl+V, Ctrl+W and Ctrl+H to workspace actions.
  In a terminal those keys belong to the program (paste, delete a word,
  backspace). While the terminal has focus, every key goes to it except the few
  the console keeps (``console_keys``, the panel toggle above all). This works by
  accepting the ShortcutOverride event, which is how a Qt widget claims a key
  ahead of the window's shortcuts.
- **Dropped files.** Chromium would navigate to a dropped file. Here a drop pastes
  the file's path, as a terminal does. That is also how Claude Code attaches an
  image file.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from functools import cache
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QGuiApplication, QKeyEvent, QKeySequence
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..terminal.pty_process import TerminalSize
from .preferences import load_terminal_font_px, save_terminal_font_px
from .theme import palette

ASSETS = Path(__file__).with_name("terminal_assets")
PAGE = ASSETS / "terminal.html"

#: Output is coalesced for this long before it crosses into the page: one
#: channel message per burst instead of one per read.
FLUSH_INTERVAL_MS = 8

# VS Code's terminal colours (Light+ / Dark+), which Claude Code's own palette
# was designed to sit on. Background, foreground and accents follow the console.
_ANSI_LIGHT = {
    "black": "#000000", "red": "#cd3131", "green": "#00bc00", "yellow": "#949800",
    "blue": "#0451a5", "magenta": "#bc05bc", "cyan": "#0598bc", "white": "#555555",
    "brightBlack": "#666666", "brightRed": "#cd3131", "brightGreen": "#14ce14",
    "brightYellow": "#b5ba00", "brightBlue": "#0451a5", "brightMagenta": "#bc05bc",
    "brightCyan": "#0598bc", "brightWhite": "#a5a5a5",
}  # fmt: skip
_ANSI_DARK = {
    "black": "#000000", "red": "#cd3131", "green": "#0dbc79", "yellow": "#e5e510",
    "blue": "#2472c8", "magenta": "#bc3fbc", "cyan": "#11a8cd", "white": "#e5e5e5",
    "brightBlack": "#666666", "brightRed": "#f14c4c", "brightGreen": "#23d18b",
    "brightYellow": "#f5f543", "brightBlue": "#3b8eea", "brightMagenta": "#d670d6",
    "brightCyan": "#29b8db", "brightWhite": "#e5e5e5",
}  # fmt: skip


def xterm_theme(dark: bool) -> dict[str, str]:
    """An xterm.js ``ITheme`` matching the console's palette."""
    p = palette(dark)
    return {
        "background": p.panel,
        "foreground": p.text,
        "cursor": p.accent,
        "cursorAccent": p.panel,
        "selectionBackground": p.accent + "55",
        **(_ANSI_DARK if dark else _ANSI_LIGHT),
    }


def prepare_web_engine() -> None:
    """Call before the QApplication exists: QtWebEngine shares GL contexts with Qt.

    Without it, building the first terminal after the application started makes
    Qt warn that WebEngine "seems to be initialized from a plugin" and can leave
    the page blank on some GPU drivers. Free to call on a machine without
    QtWebEngine, and a no-op once an application exists.
    """
    from PySide6.QtCore import QCoreApplication

    if QCoreApplication.instance() is None:
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)


@cache
def terminal_unavailable_reason() -> str | None:
    """Why this machine cannot draw the terminal, or ``None`` when it can."""
    try:
        from PySide6 import QtWebChannel, QtWebEngineCore, QtWebEngineWidgets  # noqa: F401
    except ImportError as exc:
        return f"QtWebEngine is not available ({exc})"
    if not PAGE.is_file():
        return f"the terminal page is missing from this install: {PAGE}"
    return None


def quote_path(path: str) -> str:
    """A dropped path as a terminal pastes it: quoted when it has a space in it."""
    if any(ch.isspace() for ch in path) or (sys.platform != "win32" and "'" in path):
        if sys.platform == "win32":
            return f'"{path}"'
        return "'" + path.replace("'", "'\\''") + "'"
    return path


class _Bridge(QObject):
    """The object the page sees as ``bridge`` over the QWebChannel."""

    # Python -> page
    output = Signal(str)
    paste_text = Signal(str)
    # page -> Python (re-emitted by the view as its own signals)
    ready = Signal(int, int)
    typed = Signal(str)
    resized = Signal(int, int)
    paste_requested = Signal()
    copy_requested = Signal(str)
    font_size_changed = Signal(int)

    @Slot(int, int)
    def js_ready(self, cols: int, rows: int) -> None:
        self.ready.emit(int(cols), int(rows))

    @Slot(str)
    def js_input(self, data: str) -> None:
        self.typed.emit(data)

    @Slot(int, int)
    def js_resize(self, cols: int, rows: int) -> None:
        self.resized.emit(int(cols), int(rows))

    @Slot()
    def js_paste(self) -> None:
        self.paste_requested.emit()

    @Slot(str)
    def js_copy(self, text: str) -> None:
        self.copy_requested.emit(text)

    @Slot(str)
    def js_open_url(self, url: str) -> None:
        _open_external(QUrl(url))

    @Slot(int)
    def js_font_size(self, px: int) -> None:
        self.font_size_changed.emit(int(px))


class TerminalView(QWidget):
    """One xterm.js terminal. Feed it with :meth:`write`; listen to :attr:`typed`."""

    #: The page is up and has measured itself: (cols, rows).
    ready = Signal(int, int)
    #: What the operator typed or pasted, ready for the child's stdin.
    typed = Signal(str)
    #: The terminal was resized to (cols, rows).
    resized = Signal(int, int)
    #: Ctrl+V with only an image on the clipboard: the CLI must read it itself.
    image_paste_requested = Signal()
    #: Local files dropped on the terminal (their paths were pasted): list[str].
    paths_dropped = Signal(list)

    def __init__(
        self,
        *,
        dark: bool = False,
        console_keys: Iterable[QKeySequence] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        reason = terminal_unavailable_reason()
        if reason is not None:
            raise RuntimeError(reason)
        from PySide6.QtWebChannel import QWebChannel
        from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineScript
        from PySide6.QtWebEngineWidgets import QWebEngineView

        self._console_keys = [QKeySequence(key) for key in console_keys]
        self._dark = dark
        self._ready = False
        self._size = TerminalSize(80, 24)
        self._pending: list[str] = []
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(FLUSH_INTERVAL_MS)
        self._flush_timer.timeout.connect(self._flush)

        self._web = QWebEngineView(self)
        # Off the record: no cache, cookies or storage written anywhere. The page
        # is local and has nothing to remember.
        self._profile = QWebEngineProfile()
        script = QWebEngineScript()
        script.setName("qwebchannel")
        script.setSourceCode(_qwebchannel_js())
        script.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
        script.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
        self._profile.scripts().insert(script)

        self._page = _make_page(self._profile, self._web)
        # The profile becomes the page's child: a page is destroyed before its
        # children, so the profile can never go first, whatever order the window
        # is torn down in (a profile released under a live page warns "Expect
        # troubles!" and can crash on exit).
        self._profile.setParent(self._page)
        self._web.setPage(self._page)
        self._web.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self._bridge = _Bridge(self)
        self._channel = QWebChannel(self)
        self._channel.registerObject("bridge", self._bridge)
        self._page.setWebChannel(self._channel)
        self._bridge.ready.connect(self._on_ready)
        self._bridge.typed.connect(self.typed)
        self._bridge.resized.connect(self._on_resized)
        self._bridge.paste_requested.connect(self._on_paste_requested)
        self._bridge.copy_requested.connect(self._on_copy_requested)
        self._bridge.font_size_changed.connect(save_terminal_font_px)
        # A crashed renderer leaves a grey page while the CLI runs on; reload it,
        # and the terminal draws again from the next output on.
        self._page.renderProcessTerminated.connect(self._on_renderer_gone)

        self._web.installEventFilter(self)
        for child in self._web.findChildren(QWidget):
            child.installEventFilter(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._web)
        url = QUrl.fromLocalFile(str(PAGE))
        url.setQuery(f"font={load_terminal_font_px()}")
        self._web.setUrl(url)

    # -- feeding the terminal ----------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def terminal_size(self) -> TerminalSize:
        return self._size

    def write(self, text: str) -> None:
        """Show ``text`` (raw terminal output: escapes and all)."""
        if not text:
            return
        self._pending.append(text)
        if self._ready and not self._flush_timer.isActive():
            self._flush_timer.start()

    def paste(self, text: str) -> None:
        """Paste as the terminal does: bracketed when the program asked for it."""
        if text and self._ready:
            self._bridge.paste_text.emit(text)

    def focus_terminal(self) -> None:
        self._web.setFocus(Qt.FocusReason.OtherFocusReason)
        if self._ready:
            self._page.runJavaScript("window.autoacemTerminal.focus()")

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        if self._ready:
            self._apply_theme()

    def run_javascript(self, source: str, callback=None) -> None:
        """For tests: evaluate ``source`` in the page."""
        if callback is None:
            self._page.runJavaScript(source)
        else:
            self._page.runJavaScript(source, 0, callback)

    def shutdown(self) -> None:
        """Stop feeding the page; what is still pending is dropped."""
        self._flush_timer.stop()
        self._pending.clear()

    # -- page events --------------------------------------------------------------

    def _on_ready(self, cols: int, rows: int) -> None:
        self._ready = True
        self._size = TerminalSize(cols, rows).clamped()
        self._apply_theme()
        if self._pending:
            self._flush()
        self.ready.emit(self._size.cols, self._size.rows)

    def _on_renderer_gone(self, *_args) -> None:
        self._ready = False
        self._web.reload()

    def _on_resized(self, cols: int, rows: int) -> None:
        self._size = TerminalSize(cols, rows).clamped()
        self.resized.emit(self._size.cols, self._size.rows)

    def _apply_theme(self) -> None:
        theme = json.dumps(xterm_theme(self._dark))
        self._page.runJavaScript(f"window.autoacemTerminal.setTheme({theme})")

    def _flush(self) -> None:
        if not self._pending:
            return
        data = "".join(self._pending)
        self._pending.clear()
        self._bridge.output.emit(data)

    def _on_copy_requested(self, text: str) -> None:
        if text:
            QGuiApplication.clipboard().setText(text)

    def _on_paste_requested(self) -> None:
        mime = QGuiApplication.clipboard().mimeData()
        if mime is None:
            return
        if mime.hasText() and mime.text():
            self.paste(mime.text())
        elif mime.hasUrls() and any(url.isLocalFile() for url in mime.urls()):
            self.paste(_paths_text(mime.urls()))  # files copied in Explorer / Finder
        elif mime.hasImage():
            self.image_paste_requested.emit()

    # -- Qt plumbing --------------------------------------------------------------

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # Qt override
        kind = event.type()
        if kind == QEvent.Type.ChildAdded:
            child = event.child()  # type: ignore[attr-defined]
            if isinstance(child, QWidget):
                child.installEventFilter(self)
        elif kind == QEvent.Type.ShortcutOverride and isinstance(event, QKeyEvent):
            if not self._is_console_key(event):
                event.accept()  # the terminal takes the key; window shortcuts do not fire
                return True
        elif kind in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
            mime = event.mimeData()  # type: ignore[attr-defined]
            if mime is not None and any(url.isLocalFile() for url in mime.urls()):
                event.acceptProposedAction()  # type: ignore[attr-defined]
                return True
        elif kind == QEvent.Type.Drop:
            mime = event.mimeData()  # type: ignore[attr-defined]
            if mime is not None and any(url.isLocalFile() for url in mime.urls()):
                event.acceptProposedAction()  # type: ignore[attr-defined]
                self.paste(_paths_text(mime.urls()))
                self.paths_dropped.emit([u.toLocalFile() for u in mime.urls() if u.isLocalFile()])
                self.focus_terminal()
                return True
        return super().eventFilter(watched, event)

    def _is_console_key(self, event: QKeyEvent) -> bool:
        if not self._console_keys:
            return False
        pressed = QKeySequence(event.keyCombination())
        return any(
            key.matches(pressed) == QKeySequence.SequenceMatch.ExactMatch
            for key in self._console_keys
        )


def _open_external(url: QUrl) -> None:
    """Open a link from the terminal in the system browser — web links only.

    A ``file:`` URL handed to the shell runs what it points at on Windows, and
    the text in this terminal is whatever a program printed.
    """
    if url.scheme() in ("http", "https", "mailto"):
        QDesktopServices.openUrl(url)


def _paths_text(urls) -> str:
    paths = [quote_path(url.toLocalFile()) for url in urls if url.isLocalFile()]
    return " ".join(paths) + (" " if paths else "")


@cache
def _qwebchannel_js() -> str:
    """Qt's qwebchannel.js, read from the resource QtWebChannel ships it in."""
    from PySide6 import QtWebChannel  # noqa: F401 — registers the :/qtwebchannel resource
    from PySide6.QtCore import QFile, QIODevice

    resource = QFile(":/qtwebchannel/qwebchannel.js")
    if not resource.open(QIODevice.OpenModeFlag.ReadOnly):
        raise RuntimeError("Qt's qwebchannel.js resource is missing")
    try:
        return bytes(resource.readAll().data()).decode("utf-8")
    finally:
        resource.close()


def _make_page(profile, parent):
    """A page that never navigates away from the terminal and never opens windows."""
    from PySide6.QtWebEngineCore import QWebEnginePage

    class _TerminalPage(QWebEnginePage):
        def acceptNavigationRequest(self, url, nav_type, is_main_frame) -> bool:  # Qt override
            if url.isLocalFile() and Path(url.toLocalFile()) == PAGE:
                return True
            if nav_type == QWebEnginePage.NavigationType.NavigationTypeLinkClicked:
                _open_external(url)
            return False

        def createWindow(self, _type):  # Qt override
            return None

        def javaScriptConsoleMessage(self, level, message, line, source) -> None:  # Qt override
            if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
                print(f"terminal page: {message} ({source}:{line})", file=sys.stderr)

    return _TerminalPage(profile, parent)


__all__ = [
    "TerminalView",
    "prepare_web_engine",
    "quote_path",
    "terminal_unavailable_reason",
    "xterm_theme",
]
