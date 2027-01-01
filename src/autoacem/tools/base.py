"""A tool, and the console-owned manager that runs every tool at once.

A tool's life is ``start()`` → any number of ``on_frame()`` → ``stop()``, and
its face is a :class:`ToolState` and one status line. The manager owns one
instance per tool for the whole console session, feeds each running one the
live frames, contains a tool's failures (a tool that raises goes to ``error``
with the reason; the live view and the other tools carry on), and tells
listeners when anything changed — the sidebar list and the status bar are two
such listeners.

**Threaded, the console's way.** A frame costs the drift tracker 115 ms at
512 px and 540 ms at 1024 px (measured on a laptop) — on the GUI
thread that is a console that freezes every frame. So the console builds the
manager ``threaded=True``: live frames go into a one-frame mailbox and a
worker thread processes the latest, dropping any it could not get to (a
tool works on timestamps, so a skipped frame costs a sample, not a wrong
rate). Every tool call — a frame, start, stop, a pause — holds one lock, so
Stop never lands in the middle of a frame and a frame never re-jogs a tool
that was just stopped. Listeners are then called from the worker thread
too: a GUI listener marshals (``qtui.tool_views.ToolNotifier``).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from enum import StrEnum
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel

from ..instrument.microscope import Microscope


class ToolState(StrEnum):
    #: Not running.
    IDLE = "idle"
    #: Running and acting on what it sees.
    RUNNING = "running"
    #: Running, with nothing to act on yet — no live frames (a workflow holds
    #: the scan generator, or live view is off). What it set in motion goes on.
    WAITING = "waiting"
    #: Stopped by a failure; ``status`` says what.
    ERROR = "error"


class Tool:
    """One auxiliary controller. Subclasses define ``name``, ``title``, ``Params``."""

    name: ClassVar[str]
    title: ClassVar[str]
    summary: ClassVar[str] = ""
    Params: ClassVar[type[BaseModel]]

    def __init__(self, microscope: Microscope) -> None:
        self._mic = microscope
        self.params: BaseModel = self.Params()
        self.state = ToolState.IDLE
        self.status = ""

    @property
    def running(self) -> bool:
        return self.state in (ToolState.RUNNING, ToolState.WAITING)

    def configure(self, params: BaseModel | dict[str, Any]) -> None:
        self.params = params if isinstance(params, BaseModel) else self.Params(**params)

    def start(self) -> None:
        self.state = ToolState.WAITING
        self.status = "waiting for live frames"

    def stop(self) -> None:
        self.state = ToolState.IDLE
        self.status = "stopped"

    def on_frame(self, data: np.ndarray, info: dict[str, Any]) -> None:
        """One completed live-view frame; ``info`` carries ``time_s`` and ``pixel_size_m``."""

    def on_live_paused(self) -> None:
        """The live view stopped (a workflow took the scan generator, or the operator)."""
        if self.running:
            self.state = ToolState.WAITING


class ToolManager:
    """Every tool, one instance each, for the life of the console."""

    def __init__(
        self,
        microscope: Microscope,
        tools: dict[str, type[Tool]],
        *,
        threaded: bool = False,
    ) -> None:
        self._tools = {name: cls(microscope) for name, cls in tools.items()}
        self._listeners: list[Callable[[], None]] = []
        #: Held by every call into a tool, from any thread.
        self._lock = threading.RLock()
        self._threaded = threaded
        self._mailbox: tuple[np.ndarray, dict[str, Any]] | None = None
        self._wake = threading.Condition()
        self._worker: threading.Thread | None = None
        self._closed = False
        #: Live frames offered while a tool ran, and those replaced in the
        #: mailbox before the worker got to them: a tool that sees one frame
        #: in four measures across four frames' motion, which is the first
        #: thing to know when it says TOO FAST.
        self.received = 0
        self.dropped = 0

    def subscribe(self, listener: Callable[[], None]) -> None:
        """Called after any change — from the worker thread when threaded."""
        self._listeners.append(listener)

    def _changed(self) -> None:
        for listener in list(self._listeners):
            listener()

    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def tool(self, name: str) -> Tool:
        return self._tools[name]

    def active(self) -> list[Tool]:
        return [tool for tool in self._tools.values() if tool.running]

    def _guarded(self, tool: Tool, action: Callable[[], None]) -> None:
        with self._lock:
            try:
                action()
            except Exception as exc:  # noqa: BLE001 — a tool's failure stays the tool's
                tool.state = ToolState.ERROR
                tool.status = f"{type(exc).__name__}: {exc}"

    def start(self, name: str) -> None:
        tool = self._tools[name]
        self._guarded(tool, tool.start)
        self._changed()

    def stop(self, name: str) -> None:
        tool = self._tools[name]
        self._guarded(tool, tool.stop)
        self._changed()

    def stop_all(self) -> None:
        with self._lock:
            for tool in self.active():
                self._guarded(tool, tool.stop)
        self._changed()

    def on_live_frame(self, data: np.ndarray, info: dict[str, Any]) -> None:
        """A completed live frame: processed now, or handed to the worker when threaded."""
        if not self.active():
            return
        self.received += 1
        if not self._threaded:
            self._process(data, info)
            return
        with self._wake:
            if self._closed:
                return
            if self._mailbox is not None:
                self.dropped += 1
            self._mailbox = (data, info)
            self._wake.notify()
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._run, name="autoacem-tools", daemon=True
                )
                self._worker.start()

    def _run(self) -> None:
        while True:
            with self._wake:
                while self._mailbox is None and not self._closed:
                    self._wake.wait()
                if self._closed:
                    return
                assert self._mailbox is not None
                data, info = self._mailbox
                self._mailbox = None
            self._process(data, info)

    def _process(self, data: np.ndarray, info: dict[str, Any]) -> None:
        touched = False
        with self._lock:
            for tool in self.active():
                self._guarded(tool, lambda t=tool: t.on_frame(data, info))
                touched = True
        if touched:
            self._changed()

    def on_live_paused(self) -> None:
        with self._wake:
            self._mailbox = None  # a frame from before the pause is history
        with self._lock:
            for tool in self.active():
                tool.on_live_paused()
        self._changed()

    def close(self, timeout_s: float = 5.0) -> None:
        """Stop every tool and the worker. Idempotent; the manager takes no frames after."""
        self.stop_all()
        with self._wake:
            self._closed = True
            self._mailbox = None
            self._wake.notify_all()
            worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout_s)

    def summary(self) -> str:
        """One line for the status bar: what is running, or empty."""
        active = self.active()
        if not active:
            return ""
        return f"{len(active)} tool{'s' if len(active) > 1 else ''}: " + ", ".join(
            tool.title.lower() for tool in active
        )


__all__ = ["Tool", "ToolManager", "ToolState"]
