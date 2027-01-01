"""A child process on a pseudo-terminal — the substrate of the console's Claude panel.

The panel hosts the real ``claude`` CLI (DESIGN §3.26), so the CLI has to believe it
is in a terminal: raw keys, colours, a window size of its own, and with them every
feature it has in one — voice, image paste, slash commands, permission prompts. That
takes a pseudo-terminal, and a pseudo-terminal is per operating system:

- **POSIX** (macOS, Linux): the stdlib's ``os.openpty``. The child
  is started by ``subprocess``, so all fork-and-exec work is done in C, which is the
  only safe way to fork a threaded Qt process. It runs through a three-line Python
  launcher that makes the pty its controlling terminal before exec. Without that, a
  resize would never reach the CLI as SIGWINCH.
- **Windows**: ConPTY, through pywinpty's low-level ``PTY``.
  pywinpty's own ``PtyProcess`` is avoided on purpose: it relays output through a
  loopback socket with an in-band ``'0011Ignore'`` sentinel that can land inside real
  output. ``PTY.spawn`` hands its first argument straight to ``CreateProcessW`` as the
  command line (winpty-rs 1.0.6), so the whole quoted command line goes there.

Output arrives on a reader thread and is handed to ``on_output`` as decoded text, with
a code point split across two reads held back until it is whole. ``on_exit`` fires
exactly once, on that thread, after the last output. Writes go through a writer
thread, so a large paste into a child that is not reading never blocks the GUI.
"""

from __future__ import annotations

import codecs
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from ..errors import AutoAcemError

OutputCallback = Callable[[str], None]
ExitCallback = Callable[[int | None], None]

#: How long ``terminate`` waits for a polite exit before it kills.
TERMINATE_GRACE_S = 2.0

# Run as ``python -I -c _LAUNCHER argv...`` in a new session: claim the pty as the
# controlling terminal (fd 0 is its slave side by now), then become the real child.
_LAUNCHER = (
    "import fcntl, os, sys, termios\n"
    "fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
    "try:\n"
    "    os.execvp(sys.argv[1], sys.argv[1:])\n"
    "except OSError as exc:\n"
    "    sys.stderr.write(f'cannot start {sys.argv[1]}: {exc}\\n')\n"
    "    sys.exit(127)\n"
)


class TerminalError(AutoAcemError):
    """A terminal child could not be started: no pseudo-terminal on this machine,
    or no such program."""


@dataclass(frozen=True)
class TerminalSize:
    cols: int
    rows: int

    def clamped(self) -> TerminalSize:
        # A collapsed panel reports 0 x 0; a pty of that size makes curses-style
        # programs divide by zero. One cell is the least a terminal can be.
        return TerminalSize(max(1, int(self.cols)), max(1, int(self.rows)))


def pty_unavailable_reason() -> str | None:
    """Why this machine cannot host a terminal child, or ``None`` when it can."""
    if sys.platform == "win32":
        try:
            import winpty  # noqa: F401  (pywinpty)
        except ImportError as exc:
            return f"pywinpty is not installed ({exc}); run uv sync"
        return None
    if not sys.executable:
        return "no Python interpreter path to run the pty launcher with"
    return None


class PtyProcess:
    """One child on one pseudo-terminal. Build with :func:`spawn`."""

    def __init__(self, on_output: OutputCallback, on_exit: ExitCallback) -> None:
        self._on_output = on_output
        self._on_exit = on_exit
        self._writes: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._exit_code: int | None = None
        self._exited = threading.Event()
        self._writer: threading.Thread | None = None
        self._reader: threading.Thread | None = None

    # -- public surface -----------------------------------------------------------

    @property
    def pid(self) -> int:
        raise NotImplementedError

    @property
    def exit_code(self) -> int | None:
        """The child's exit status once it has exited (negative: killed by that
        signal, POSIX); ``None`` while it runs or when the OS would not say."""
        return self._exit_code

    def is_alive(self) -> bool:
        return not self._exited.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the child has exited, its output is drained and ``on_exit`` ran."""
        return self._exited.wait(timeout)

    def write(self, text: str) -> None:
        """Send keystrokes (or pasted text) to the child; dropped once it exited."""
        if text and not self._exited.is_set():
            self._writes.put(text)

    def resize(self, size: TerminalSize) -> None:
        raise NotImplementedError

    def terminate(self, grace_s: float = TERMINATE_GRACE_S) -> None:
        raise NotImplementedError

    # -- shared machinery -------------------------------------------------------

    def _start_threads(self, name: str) -> None:
        self._writer = threading.Thread(target=self._write_loop, name=f"{name}-writer", daemon=True)
        self._reader = threading.Thread(target=self._read_loop, name=f"{name}-reader", daemon=True)
        self._writer.start()
        self._reader.start()

    def _write_loop(self) -> None:
        while True:
            text = self._writes.get()
            if text is None:
                return
            try:
                self._write_now(text)
            except OSError:
                return  # the child is gone; the reader reports the exit

    def _finish(self, code: int | None) -> None:
        """Last act of the reader thread: stop the writer, record, notify once."""
        self._writes.put(None)
        if self._writer is not None:
            self._writer.join(1.0)
        self._release()
        self._exit_code = code
        try:
            self._on_exit(code)
        finally:
            self._exited.set()

    def _emit(self, text: str) -> None:
        if text:
            self._on_output(text)

    def _write_now(self, text: str) -> None:
        raise NotImplementedError

    def _read_loop(self) -> None:
        raise NotImplementedError

    def _release(self) -> None:
        """Free the OS handles once both threads are done with them."""


class _PosixPty(PtyProcess):
    def __init__(
        self,
        argv: Sequence[str],
        cwd: Path | None,
        env: Mapping[str, str],
        size: TerminalSize,
        on_output: OutputCallback,
        on_exit: ExitCallback,
    ) -> None:
        super().__init__(on_output, on_exit)
        master, slave = os.openpty()
        try:
            _set_winsize(slave, size)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _LAUNCHER, *argv],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                cwd=None if cwd is None else str(cwd),
                env=dict(env),
                start_new_session=True,
                close_fds=True,
            )
        except BaseException:
            os.close(master)
            raise
        finally:
            os.close(slave)
        self._master = master
        self._start_threads(f"pty-{self._proc.pid}")

    @property
    def pid(self) -> int:
        return self._proc.pid

    def resize(self, size: TerminalSize) -> None:
        if self._exited.is_set():
            return
        with suppress(OSError):
            _set_winsize(self._master, size)

    def terminate(self, grace_s: float = TERMINATE_GRACE_S) -> None:
        if self._proc.poll() is None:
            # What closing a terminal window does: hang up the whole session.
            self._signal_group(signal.SIGHUP)
            try:
                self._proc.wait(grace_s)
            except subprocess.TimeoutExpired:
                self._signal_group(signal.SIGKILL)
                with suppress(subprocess.TimeoutExpired):
                    self._proc.wait(grace_s)
        self._exited.wait(grace_s)

    def _signal_group(self, sig: signal.Signals) -> None:
        # start_new_session made the child a session and group leader: its pid
        # is the group, and the group holds whatever it started on this tty.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(self._proc.pid, sig)

    def _write_now(self, text: str) -> None:
        view = memoryview(text.encode("utf-8", "replace"))
        while view:
            written = os.write(self._master, view)
            view = view[written:]

    def _read_loop(self) -> None:
        import select

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            try:
                ready, _, _ = select.select([self._master], [], [], 0.25)
            except (OSError, ValueError):
                break
            if not ready:
                # Linux reports the slave side's last close as EIO on read, macOS
                # as EOF — but only once EVERY holder of it is gone, and a
                # grandchild that escaped the group can hold it forever. The
                # child's own exit, with nothing left to read, is the end.
                if self._proc.poll() is not None:
                    break
                continue
            try:
                data = os.read(self._master, 65536)
            except OSError:
                data = b""
            if not data:
                break
            self._emit(decoder.decode(data))
        self._emit(decoder.decode(b"", final=True))
        try:
            code: int | None = self._proc.wait(TERMINATE_GRACE_S)
        except subprocess.TimeoutExpired:
            code = None
        self._finish(code)

    def _release(self) -> None:
        with suppress(OSError):
            os.close(self._master)


class _WindowsPty(PtyProcess):  # pragma: no cover — exercised on Windows only
    def __init__(
        self,
        argv: Sequence[str],
        cwd: Path | None,
        env: Mapping[str, str],
        size: TerminalSize,
        on_output: OutputCallback,
        on_exit: ExitCallback,
    ) -> None:
        super().__init__(on_output, on_exit)
        try:
            from winpty import PTY
        except ImportError as exc:
            raise TerminalError(f"pywinpty is not installed ({exc}); run uv sync") from exc
        self._pty = PTY(size.cols, size.rows)
        # CreateProcessW wants a double-NUL-terminated block; pywinpty appends the
        # final NUL. Sorted case-insensitively, as the Win32 documentation asks.
        block = "".join(
            f"{key}={value}\0" for key, value in sorted(env.items(), key=lambda kv: kv[0].upper())
        )
        try:
            self._pty.spawn(
                windows_command_line(argv),
                cwd=None if cwd is None else str(cwd),
                env=block,
            )
        except Exception as exc:  # WinptyError carries the Win32 reason
            raise TerminalError(f"cannot start {argv[0]}: {exc}") from exc
        self._start_threads(f"conpty-{self._pty.pid}")

    @property
    def pid(self) -> int:
        return int(self._pty.pid or 0)

    def resize(self, size: TerminalSize) -> None:
        if self._exited.is_set():
            return
        with suppress(Exception):
            self._pty.set_size(size.cols, size.rows)

    def terminate(self, grace_s: float = TERMINATE_GRACE_S) -> None:
        if self._pty.isalive():
            # os.kill on Windows is TerminateProcess. Closing the pseudoconsole
            # afterwards (winpty-rs does it when the process ends) sends
            # CTRL_CLOSE_EVENT to everything else still attached to it.
            with suppress(OSError):
                os.kill(self.pid, signal.SIGTERM)
        self._exited.wait(grace_s)

    def _write_now(self, text: str) -> None:
        self._pty.write(text)

    def _read_loop(self) -> None:
        while True:
            try:
                text = self._pty.read(blocking=True)
            except Exception:  # noqa: BLE001 — WinptyError once the pipe is closed
                break
            if text:
                self._emit(str(text))
                continue
            if self._pty.iseof() or not self._pty.isalive():
                break
            time.sleep(0.01)
        code: int | None = None
        with suppress(Exception):
            code = self._pty.get_exitstatus()
        self._finish(code)


def windows_command_line(argv: Sequence[str]) -> str:
    """One CreateProcessW command line for ``argv``; batch shims go through cmd.

    An npm-installed CLI is ``claude.cmd``, which CreateProcessW cannot run by
    itself. ``cmd /s /c "<line>"`` strips exactly the outer quotes and runs the
    rest verbatim, so the inner line keeps list2cmdline's quoting.
    """
    line = subprocess.list2cmdline(list(argv))
    if Path(argv[0]).suffix.lower() in {".cmd", ".bat"}:
        return f'cmd.exe /d /s /c "{line}"'
    return line


def spawn(
    argv: Sequence[str],
    *,
    cwd: Path | None,
    env: Mapping[str, str],
    size: TerminalSize,
    on_output: OutputCallback,
    on_exit: ExitCallback,
) -> PtyProcess:
    """Start ``argv`` on a fresh pseudo-terminal of ``size``.

    ``argv[0]`` should be a resolved path (see ``autoacem.terminal.claude``).
    Raises :class:`TerminalError` when the terminal cannot be made or the program
    cannot be started.
    """
    if not argv:
        raise TerminalError("nothing to run: empty command")
    reason = pty_unavailable_reason()
    if reason is not None:
        raise TerminalError(reason)
    size = size.clamped()
    if sys.platform == "win32":
        return _WindowsPty(argv, cwd, env, size, on_output, on_exit)
    try:
        return _PosixPty(argv, cwd, env, size, on_output, on_exit)
    except OSError as exc:
        raise TerminalError(f"cannot start {argv[0]}: {exc}") from exc


def _set_winsize(fd: int, size: TerminalSize) -> None:
    import fcntl
    import struct
    import termios

    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", size.rows, size.cols, 0, 0))


__all__ = [
    "PtyProcess",
    "TerminalError",
    "TerminalSize",
    "pty_unavailable_reason",
    "spawn",
    "windows_command_line",
]
