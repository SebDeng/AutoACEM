"""Native desktop shell for the AutoACEM console.

Hosts the FastAPI service on a loopback port in a background thread and opens
the web UI in a native window (WebView2 on Windows, WKWebView on macOS) via
pywebview — no browser chrome, no address bar, just the console.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import uvicorn

from .config import SiteConfig, load_config
from .errors import AutoAcemError
from .service import create_app

_WINDOW_BG = "#eceff1"  # matches the light theme ground: no flash on load


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ServerHandle:
    """A uvicorn server running on a daemon thread, with clean shutdown."""

    def __init__(
        self,
        config: SiteConfig,
        *,
        port: int | None = None,
        session_path: str | Path | None = None,
    ) -> None:
        self.port = port if port is not None else _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._server = uvicorn.Server(
            uvicorn.Config(
                create_app(config, session_path=session_path),
                host="127.0.0.1",
                port=self.port,
                log_level="warning",
            )
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self, *, timeout_s: float = 15.0) -> None:
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self._server.started:
            if not self._thread.is_alive():
                raise AutoAcemError("the console service exited during startup")
            if time.monotonic() > deadline:
                raise AutoAcemError("the console service did not start in time")
            time.sleep(0.05)

    def stop(self, *, timeout_s: float = 5.0) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=timeout_s)


def run_app(
    config_path: str | Path,
    *,
    width: int = 1380,
    height: int = 880,
    session_path: str | Path | None = None,
) -> int:
    """Launch the native console window. Returns a process exit code."""
    import webview  # heavy import; only the `app` subcommand pays for it

    from .session import Session

    if session_path is not None:
        Session.peek(session_path)
    config = load_config(config_path)
    server = ServerHandle(config, session_path=session_path)
    server.start()
    try:
        webview.create_window(
            "AutoACEM",
            server.base_url,
            width=width,
            height=height,
            min_size=(1024, 700),
            maximized=True,
            background_color=_WINDOW_BG,
        )
        webview.start()  # blocks until the window is closed
    finally:
        server.stop()
    return 0


__all__ = ["ServerHandle", "run_app"]
