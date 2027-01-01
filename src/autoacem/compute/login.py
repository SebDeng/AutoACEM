"""One login to the cluster, held for every process on this machine.

On macOS and Linux the operator logs in once with ``ssh cluster.example.org``
and answers the second factor (Duo) there, and every ``ssh``/``rsync`` the
compute plane runs rides that ControlMaster socket (``OpenSshTransport``).
Windows OpenSSH has no ControlMaster, so there every command would be a new
login and a new Duo: unusable for an agent that polls. This module is the same
arrangement built in Python, for Windows.

``autoacem compute login`` runs ``hold_login``: one ``asyncssh`` connection
(the operator's key from ``~/.ssh``, then Duo, answered on the terminal or by
the site's ``duo_answer``), held with keepalives for ``login_hours``, and
offered on a loopback port to the processes on this machine that can read
the token it writes into the operator's profile
(``~/.autoacem/ssh/<user>@<host>.json``). ``HeldTransport`` is the client,
standard library only: the console, the service, the CLI and an agent's
commands ride the held login and never prompt, and a missing login is one
sentence naming the command to run, exactly as for a lapsed ControlMaster.
``SlurmOverSsh`` and everything above it do not change.

The held login ends at ``login_hours``, on ``autoacem compute logout``, on
Ctrl-C in its window, or when the connection drops (a keepalive fails): a
dropped connection is a new login, as with a ControlMaster. Slurm jobs and the file
protocol outlive it, so a lease or a task in flight loses nothing.

What it refuses: a password prompt is never answered (no password is typed
into AutoACEM), and a Duo prompt is answered only with an option (``1``,
``push``) or what the operator types at the terminal.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import os
import re
import secrets
import shlex
import socket
import subprocess
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from ..errors import ComputeError

if TYPE_CHECKING:
    from .config import ComputeConfig

logger = logging.getLogger(__name__)

#: Overrides where held logins are recorded (tests; a second operator profile).
LOGIN_DIR_ENV = "AUTOACEM_LOGIN_DIR"
#: A transfer may take this long: a 4.36 GB EMPAD set at 10 Mbit/s is an hour.
TRANSFER_TIMEOUT_S = 6 * 3600.0
#: The longest request line the holder reads (base64 of a stdin payload).
_LINE_LIMIT = 64 * 1024 * 1024
#: Duo's prompt, as pam_duo words it: "Passcode or option (1-3): ".
DUO_PROMPT = re.compile(r"passcode or option", re.IGNORECASE)
#: Any prompt for a password, which this module never answers.
PASSWORD_PROMPT = re.compile(r"password", re.IGNORECASE)
#: The chunk a bandwidth-capped upload writes between pauses.
_THROTTLE_CHUNK = 256 * 1024


def login_dir() -> Path:
    """Where held logins are recorded: the operator's profile, never the repository."""
    override = os.environ.get(LOGIN_DIR_ENV, "").strip()
    return Path(override).expanduser() if override else Path.home() / ".autoacem" / "ssh"


def _target(host: str, user: str | None) -> str:
    return f"{user}@{host}" if user else host


def login_record_path(host: str, user: str | None) -> Path:
    """The file a held login for ``user@host`` writes: port, token, pid, until."""
    name = re.sub(r"[^A-Za-z0-9_.@-]", "_", _target(host, user))
    return login_dir() / f"{name}.json"


def _no_login(target: str) -> ComputeError:
    return ComputeError(
        f"no login to {target} is held on this machine: run `autoacem compute login --config "
        "<site config>` once (it answers Duo and holds the connection); every compute command "
        "rides it"
    )


def _b64(data: bytes | None) -> str | None:
    return None if data is None else base64.b64encode(data).decode("ascii")


def _unb64(text: str | None) -> bytes:
    return b"" if not text else base64.b64decode(text)


# -- the client: every process that is not the holder -------------------------------


class HeldTransport:
    """``SshTransport`` over the login ``autoacem compute login`` holds. Never prompts."""

    def __init__(self, host: str, *, user: str | None = None) -> None:
        self.host = host
        self.user = user

    @property
    def target(self) -> str:
        return _target(self.host, self.user)

    def describe(self) -> str:
        return f"the login held for {self.target}"

    def _record(self) -> dict[str, Any]:
        path = login_record_path(self.host, self.user)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise _no_login(self.target) from None
        except (OSError, ValueError) as exc:
            raise ComputeError(f"the held-login record {path} is unreadable ({exc}); log in again") from exc
        if not isinstance(record, dict) or "port" not in record or "token" not in record:
            raise ComputeError(f"the held-login record {path} is not one; log in again")
        return record

    def _call(self, request: dict[str, Any], timeout: float) -> dict[str, Any]:
        record = self._record()
        try:
            sock = socket.create_connection(("127.0.0.1", int(record["port"])), timeout=10)
        except OSError:
            # The record outlived its holder (a crash, a closed window): say so as the fix.
            raise _no_login(self.target) from None
        payload = json.dumps({**request, "token": record["token"]}).encode("utf-8") + b"\n"
        try:
            with sock:
                sock.settimeout(timeout)
                sock.sendall(payload)
                with sock.makefile("rb") as reply_stream:
                    line = reply_stream.readline()
        except TimeoutError as exc:
            raise ComputeError(f"{self.describe()} did not answer {request.get('op')} within {timeout:g} s") from exc
        except OSError as exc:
            raise ComputeError(f"{self.describe()} dropped the request: {exc}") from exc
        if not line:
            raise ComputeError(f"{self.describe()} closed without answering (the connection may have dropped)")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise ComputeError(str(reply.get("error") or "the held login refused the request"))
        return reply

    def run(
        self, argv: Sequence[str], *, input: bytes | None = None, timeout: float = 60.0
    ) -> subprocess.CompletedProcess[bytes]:
        reply = self._call(
            {"op": "run", "argv": list(argv), "input": _b64(input), "timeout": timeout}, timeout + 30.0
        )
        return subprocess.CompletedProcess(
            list(argv), int(reply["returncode"]), _unb64(reply.get("stdout")), _unb64(reply.get("stderr"))
        )

    def upload_tree(self, local: Path, remote: str) -> int:
        reply = self._call(
            {"op": "upload_tree", "local": str(Path(local).resolve()), "remote": remote}, TRANSFER_TIMEOUT_S
        )
        return int(reply["bytes"])

    def download_files(self, remote: str, rel_paths: Sequence[str], local: Path) -> None:
        if not rel_paths:
            return
        self._call(
            {"op": "download_files", "remote": remote, "rel_paths": list(rel_paths), "local": str(Path(local).resolve())},
            TRANSFER_TIMEOUT_S,
        )

    def status(self) -> dict[str, Any]:
        """Who holds the login, since and until when."""
        return self._call({"op": "status"}, 30.0)

    def logout(self) -> None:
        """End the held login; the record goes with it."""
        self._call({"op": "logout"}, 30.0)


def held_login_status(host: str, user: str | None) -> dict[str, Any] | None:
    """The held login's status, or ``None`` when none answers."""
    try:
        return HeldTransport(host, user=user).status()
    except ComputeError:
        return None


# -- the holder: ``autoacem compute login`` ------------------------------------------------

#: ``ask(name, instructions, prompt, echo)`` answers one prompt at the terminal.
Ask = Callable[[str, str, str, bool], str]


class DuoAnswerer:
    """Answers keyboard-interactive challenges: Duo by the site's option or the terminal.

    A password prompt is refused (the method fails, nothing is sent). A Duo
    prompt takes ``duo_answer`` when the site set one, else the terminal's
    answer. A challenge with no prompts (Duo's "Success. Logging you in...")
    takes an empty answer.
    """

    def __init__(self, *, duo_answer: str | None, ask: Ask | None, say: Callable[[str], None]) -> None:
        self.duo_answer = duo_answer
        self.ask = ask
        self.say = say
        self.refused: str | None = None

    async def __call__(self, name: str, instructions: str, prompts: Sequence[tuple[str, bool]]) -> list[str] | None:
        answers: list[str] = []
        for text, echo in prompts:
            if PASSWORD_PROMPT.search(text) and not DUO_PROMPT.search(text):
                self.refused = (
                    "the server asked for a password; AutoACEM never sends one. Enrol the key this "
                    "machine uses with the cluster, then log in again"
                )
                return None
            if self.duo_answer is not None and DUO_PROMPT.search(text):
                self.say(f"Duo: answered {self.duo_answer!r}; approve the request on your phone")
                answers.append(self.duo_answer)
                continue
            if self.ask is None:
                self.refused = (
                    "the server asked a question (Duo) and there is no terminal to answer it: set "
                    "duo_answer: 1 in the compute block, or run the login in a terminal"
                )
                return None
            answer = await asyncio.get_running_loop().run_in_executor(
                None, self.ask, name, instructions, text, echo
            )
            answers.append(answer)
        return answers


def _client_factory(answerer: DuoAnswerer) -> Callable[[], Any]:
    import asyncssh

    class _Client(asyncssh.SSHClient):
        def kbdint_auth_requested(self) -> str:
            return ""  # let the server pick: Duo's pam module

        def kbdint_challenge_received(
            self, name: str, instructions: str, lang: str, prompts: Sequence[tuple[str, bool]]
        ) -> Awaitable[list[str] | None]:
            return answerer(name, instructions, prompts)

        def password_auth_requested(self) -> None:
            return None  # never a password

    return _Client


class _Holder:
    """The loopback side of a held login: one request per TCP connection, a JSON line each way."""

    def __init__(self, conn: Any, *, token: str, bwlimit_mbit: int, target: str) -> None:
        self.conn = conn
        self.token = token
        self.bwlimit_mbit = bwlimit_mbit
        self.target = target
        self.since = datetime.now().astimezone()
        self.until = self.since
        self.stop = asyncio.Event()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await reader.readline()
            request = json.loads(line) if line else {}
            if not hmac.compare_digest(str(request.get("token", "")), self.token):
                reply: dict[str, Any] = {"ok": False, "error": "the held login refused a request without its token"}
            else:
                reply = await self.dispatch(request)
        except Exception as exc:  # noqa: BLE001 — a failed request is an answer, never a dead holder
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            writer.write(json.dumps(reply).encode("utf-8") + b"\n")
            await writer.drain()
        finally:
            writer.close()

    async def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "run":
            return await self.run(list(request["argv"]), _unb64(request.get("input")) if request.get("input") else None,
                                  float(request.get("timeout", 60.0)))
        if op == "upload_tree":
            return {"ok": True, "bytes": await self.upload_tree(Path(request["local"]), str(request["remote"]))}
        if op == "download_files":
            await self.download_files(str(request["remote"]), list(request["rel_paths"]), Path(request["local"]))
            return {"ok": True}
        if op == "status":
            return {"ok": True, "target": self.target, "pid": os.getpid(),
                    "since": self.since.isoformat(timespec="seconds"),
                    "until": self.until.isoformat(timespec="seconds")}
        if op == "logout":
            self.stop.set()
            return {"ok": True}
        return {"ok": False, "error": f"unknown request {op!r}"}

    async def run(self, argv: list[str], data: bytes | None, timeout: float) -> dict[str, Any]:
        import asyncssh

        command = shlex.join(argv)
        # No input is an empty stdin, as `ssh host cmd </dev/null`: a command that reads
        # stdin ends instead of waiting for an EOF that would never come.
        stdin: dict[str, Any] = {"input": data} if data else {"stdin": asyncssh.DEVNULL}
        try:
            result = await asyncio.wait_for(
                self.conn.run(command, encoding=None, check=False, **stdin), timeout
            )
        except TimeoutError:
            return {"ok": False, "error": f"ssh {self.target}: {command} timed out after {timeout:g} s"}
        code = result.returncode if result.returncode is not None else -1
        return {"ok": True, "returncode": code, "stdout": _b64(result.stdout or b""),
                "stderr": _b64(result.stderr or b"")}

    async def upload_tree(self, local: Path, remote: str) -> int:
        """``local/``'s contents into ``remote/``, as ``rsync -a local/ remote/`` copies them."""
        if not local.is_dir():
            raise ComputeError(f"nothing to upload: {local} is not a directory on this machine")
        remote = remote.rstrip("/")
        total = 0
        async with self.conn.start_sftp_client() as sftp:
            await sftp.makedirs(remote, exist_ok=True)
            made = {remote}
            for path in sorted(local.rglob("*")):
                rel = path.relative_to(local).as_posix()
                dest = f"{remote}/{rel}"
                if path.is_dir():
                    if dest not in made:
                        await sftp.makedirs(dest, exist_ok=True)
                        made.add(dest)
                    continue
                parent = dest.rsplit("/", 1)[0]
                if parent not in made:
                    await sftp.makedirs(parent, exist_ok=True)
                    made.add(parent)
                if self.bwlimit_mbit > 0:
                    await self._throttled_put(sftp, path, dest)
                else:
                    await sftp.put(str(path), dest)
                total += path.stat().st_size
        return total

    async def _throttled_put(self, sftp: Any, path: Path, dest: str) -> None:
        rate = self.bwlimit_mbit * 125_000.0  # bytes per second
        loop = asyncio.get_running_loop()
        start, sent = loop.time(), 0
        async with sftp.open(dest, "wb") as remote_file:
            with path.open("rb") as local_file:
                while chunk := local_file.read(_THROTTLE_CHUNK):
                    await remote_file.write(chunk)
                    sent += len(chunk)
                    ahead = sent / rate - (loop.time() - start)
                    if ahead > 0:
                        await asyncio.sleep(ahead)

    async def download_files(self, remote: str, rel_paths: list[str], local: Path) -> None:
        remote = remote.rstrip("/")
        async with self.conn.start_sftp_client() as sftp:
            for rel in rel_paths:
                parts = PurePosixPath(rel).parts
                if not parts or PurePosixPath(rel).is_absolute() or ".." in parts:
                    raise ComputeError(f"refusing to bring back {rel!r}: not a path inside {remote}")
                dest = local.joinpath(*parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                await sftp.get(f"{remote}/{rel}", str(dest))


def _write_record(path: Path, record: dict[str, Any]) -> None:
    """Atomically, readable by the operator alone where the OS lets us say so."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    os.replace(tmp, path)


def _remove_record(path: Path, token: str) -> None:
    """Remove the record if it is still this holder's (a newer login may have replaced it)."""
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("token") == token:
            path.unlink()
    except (OSError, ValueError):
        pass


async def hold_login(
    config: ComputeConfig,
    *,
    hours: float | None = None,
    duo_answer: str | None = None,
    ask: Ask | None = None,
    say: Callable[[str], None] = print,
    connect_options: dict[str, Any] | None = None,
) -> int:
    """Log in once and hold the connection for this machine's processes; returns an exit code.

    ``duo_answer`` overrides the config's. ``ask`` answers prompts at a
    terminal (``None``: there is none). ``connect_options`` go to
    ``asyncssh.connect`` (the tests' port and host keys); the operator's
    ``~/.ssh/config`` and ``known_hosts`` apply otherwise.
    """
    import asyncssh

    if config.host is None:
        raise ComputeError("a held login needs the compute block's host")
    target = _target(config.host, config.user)
    record_path = login_record_path(config.host, config.user)
    held = held_login_status(config.host, config.user)
    if held is not None:
        say(f"a login to {target} is already held (since {held['since']}, until {held['until']}); nothing to do")
        return 0
    hours = config.login_hours if hours is None else hours
    answerer = DuoAnswerer(duo_answer=duo_answer if duo_answer is not None else config.duo_answer, ask=ask, say=say)
    options: dict[str, Any] = {
        "username": config.user,
        "client_factory": _client_factory(answerer),
        "keepalive_interval": 30,
        "keepalive_count_max": 3,
        "connect_timeout": 20,
        "login_timeout": 180,  # Duo waits about a minute for the phone
    }
    options.update(connect_options or {})
    say(f"logging in to {target} ...")
    try:
        conn = await asyncssh.connect(config.host, **options)
    except asyncssh.HostKeyNotVerifiable as exc:
        raise ComputeError(
            f"the host key of {config.host} is not in ~/.ssh/known_hosts ({exc}): log in once with "
            f"`ssh {target}` in a terminal, compare the fingerprint with the one the cluster publishes, "
            "accept it, then run the login again"
        ) from exc
    except asyncssh.KeyImportError as exc:
        raise ComputeError(
            f"the key could not be read ({exc}): a key with a passphrase needs the ssh-agent; "
            "load it there, or use a key Duo already guards"
        ) from exc
    except asyncssh.PermissionDenied as exc:
        raise ComputeError(f"{target} refused the login: {answerer.refused or exc}") from exc
    except (OSError, asyncssh.Error) as exc:
        raise ComputeError(f"cannot reach {target}: {exc}") from exc

    token = secrets.token_urlsafe(32)
    holder = _Holder(conn, token=token, bwlimit_mbit=config.bwlimit_mbit, target=target)
    holder.until = holder.since + timedelta(hours=hours)
    server = await asyncio.start_server(holder.handle, "127.0.0.1", 0, limit=_LINE_LIMIT)
    port = server.sockets[0].getsockname()[1]
    _write_record(record_path, {
        "target": target, "port": port, "token": token, "pid": os.getpid(),
        "since": holder.since.isoformat(timespec="seconds"), "until": holder.until.isoformat(timespec="seconds"),
    })
    say(
        f"logged in to {target}; holding the connection until {holder.until:%Y-%m-%d %H:%M} "
        f"({hours:g} h). Compute commands on this machine ride it. End it with "
        "`autoacem compute logout --config <site config>` or Ctrl-C here."
    )
    stop = asyncio.ensure_future(holder.stop.wait())
    dropped = asyncio.ensure_future(conn.wait_closed())
    expired = asyncio.ensure_future(asyncio.sleep(hours * 3600.0))
    code = 0
    try:
        done, _pending = await asyncio.wait({stop, dropped, expired}, return_when=asyncio.FIRST_COMPLETED)
        if dropped in done:
            say(f"the connection to {target} dropped at {datetime.now().astimezone():%H:%M}; log in again to resume")
            code = 1
        elif expired in done:
            say(f"the login to {target} reached its {hours:g} h and ends")
        else:
            say(f"logged out of {target}")
    finally:
        for future in (stop, dropped, expired):
            future.cancel()
        _remove_record(record_path, token)
        server.close()
        conn.close()
        try:
            await asyncio.wait_for(server.wait_closed(), 5)
        except (TimeoutError, OSError):
            pass
    return code


__all__ = [
    "DUO_PROMPT",
    "LOGIN_DIR_ENV",
    "PASSWORD_PROMPT",
    "DuoAnswerer",
    "HeldTransport",
    "held_login_status",
    "hold_login",
    "login_dir",
    "login_record_path",
]
