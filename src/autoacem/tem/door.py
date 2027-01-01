"""The one door to the column for the TEM surface, and the operator's stop.

It works with a separate E-stop window, the operator's button, which sets the
flag and sweeps the processes:

* **The STOP flag** is a file. While it exists nothing reaches the column: the
  door refuses before connecting, and :class:`DoorMicroscope` refuses every
  call after that. Only the operator clears it, from the E-stop window.
* **PID registration**: ``<pid_dir>/<pid>`` holding the process start time, so
  the E-stop's fast path can kill this process (it checks the start time
  against a reused PID). Needs ``psutil``; without it registration is skipped and said so
  — the E-stop still kills every process holding an AutoScript connection.
* **The watcher** hard-exits the process within ~0.1 s of the flag appearing:
  a command in flight does not get to finish. A stage move already started is the one
  thing it cannot stop (AutoScript has no stop for one), which is why the moves are small.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import threading
import time
from pathlib import Path
from typing import Any

from ..errors import SafetyError
from ..instrument.microscope import Microscope

#: Exit status when the watcher kills the process on the flag.
STOP_EXIT_CODE = 70


class EStopEngaged(SafetyError):
    """The operator's E-stop flag exists: nothing may reach the column."""


class Door:
    """The STOP flag, the PID registration and the watcher, for one process."""

    def __init__(
        self,
        stop_flag: Path | None,
        pid_dir: Path | None = None,
        *,
        poll_s: float = 0.1,
    ) -> None:
        self.stop_flag = None if stop_flag is None else Path(stop_flag)
        self.pid_dir = None if pid_dir is None else Path(pid_dir)
        self._poll_s = poll_s
        self._pid_file: Path | None = None
        self._watcher: threading.Thread | None = None
        self._closed = threading.Event()

    def engaged(self) -> bool:
        return self.stop_flag is not None and self.stop_flag.exists()

    def check(self) -> None:
        """Refuse while the flag exists; say who set it and when, if the flag says."""
        if not self.engaged():
            return
        try:
            said = self.stop_flag.read_text(encoding="utf-8").strip()  # type: ignore[union-attr]
        except OSError:
            said = "(unreadable)"
        raise EStopEngaged(
            f"E-stop is engaged ({self.stop_flag}: {said}); nothing reaches the column until "
            "the operator clears it in the E-stop window. Do not delete the flag yourself."
        )

    def register(self) -> str:
        """Make this process killable by the E-stop; return what was done, for the record."""
        if self.pid_dir is None:
            return "no pid_dir configured: not registered with the E-stop"
        try:
            import psutil
        except ImportError:
            return "psutil missing: not registered (the E-stop still kills AutoScript clients)"
        self.pid_dir.mkdir(parents=True, exist_ok=True)
        pid_file = self.pid_dir / str(os.getpid())
        pid_file.write_text(repr(psutil.Process().create_time()), encoding="utf-8")
        self._pid_file = pid_file
        atexit.register(self.unregister)
        return f"registered pid {os.getpid()} in {self.pid_dir}"

    def close(self) -> None:
        """Stop watching and unregister: this process is done with the column."""
        self._closed.set()
        self.unregister()

    def unregister(self) -> None:
        if self._pid_file is not None:
            with contextlib.suppress(OSError):
                self._pid_file.unlink(missing_ok=True)
            self._pid_file = None

    def watch(
        self, stop: threading.Event | None = None, *, hard_exit: bool = True
    ) -> threading.Event:
        """Start the watcher: set ``stop`` on the flag, then (``hard_exit``) exit at once.

        The event is what the plan driver checks between steps; the hard exit
        is what makes a command in flight end. Tests pass ``hard_exit=False``.
        """
        event = stop if stop is not None else threading.Event()
        if self.stop_flag is None or self._watcher is not None:
            return event

        def run() -> None:
            while not self._closed.is_set():
                if self.engaged():
                    event.set()
                    if hard_exit:
                        os._exit(STOP_EXIT_CODE)
                    return
                time.sleep(self._poll_s)

        self._watcher = threading.Thread(target=run, name="estop-watch", daemon=True)
        self._watcher.start()
        return event


def _guarded(name: str) -> Any:
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._door.check()
        return getattr(self._inner, name)(*args, **kwargs)

    method.__name__ = name
    method.__doc__ = f"``{name}`` on the column, after the door's STOP check."
    return method


def _public_methods() -> list[str]:
    return sorted(
        name
        for name in dir(Microscope)
        if not name.startswith("_") and callable(getattr(Microscope, name, None))
    )


def _close(self: Any) -> None:
    """Always allowed: closing the connection is never what a stop forbids."""
    self._inner.close()


def _init(self: Any, inner: Microscope, door: Door) -> None:
    self._inner = inner
    self._door = door


_namespace: dict[str, Any] = {name: _guarded(name) for name in _public_methods()}
_namespace.update(
    {
        "__init__": _init,
        "close": _close,
        "__doc__": (
            "A Microscope whose every call passes the door first.\n\n"
            "Built from the ABC's own method list, so a verb added to the ABC is "
            "guarded without anyone remembering to guard it; ``close`` is the one "
            "exception."
        ),
        "__module__": __name__,
    }
)
DoorMicroscope: Any = type(Microscope)("DoorMicroscope", (Microscope,), _namespace)


def through_door(inner: Microscope, door: Door) -> Microscope:
    """``inner`` behind the door: every call checks the STOP flag first."""
    return DoorMicroscope(inner, door)


__all__ = ["STOP_EXIT_CODE", "Door", "DoorMicroscope", "EStopEngaged", "through_door"]
