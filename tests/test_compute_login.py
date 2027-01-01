"""The held login (``compute/login.py``) against an in-process SSH server that asks like Duo.

No cluster and no network: ``asyncssh`` serves on 127.0.0.1 with a
keyboard-interactive challenge worded as pam_duo words it, a handful of
commands emulated in Python (so the test runs the same on Windows), and SFTP
rooted in a temporary folder. The holder runs in a thread as
``autoacem compute login`` runs it; every assertion goes through
``HeldTransport``, the client every other process uses.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import asyncssh
import pytest

from autoacem.compute.config import ComputeConfig
from autoacem.compute.login import (
    LOGIN_DIR_ENV,
    DuoAnswerer,
    HeldTransport,
    held_login_status,
    hold_login,
    login_record_path,
)
from autoacem.compute.slurm import OpenSshTransport, SlurmOverSsh, make_transport
from autoacem.errors import ComputeError

DUO_PROMPT_TEXT = (
    "Duo two-factor login for someone\n\nEnter a passcode or select one of the following options:\n\n"
    " 1. Duo Push to XXX-XXX-0000\n\nPasscode or option (1-1): "
)


class FakeCluster:
    """An SSH server on a background loop: Duo-like challenge, emulated commands, rooted SFTP."""

    def __init__(self, root: Path, prompt: str = DUO_PROMPT_TEXT, accept: str = "1") -> None:
        self.root = root
        self.prompt = prompt
        self.accept = accept
        self.responses: list[list[str]] = []
        self.commands: list[str] = []
        self.connections: list[Any] = []
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.server = self._call(self._start())
        self.port = self.server.sockets[0].getsockname()[1]

    def _call(self, coro: Any, timeout: float = 20.0) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _start(self) -> Any:
        cluster = self

        class Server(asyncssh.SSHServer):
            def connection_made(self, conn: Any) -> None:
                cluster.connections.append(conn)

            def begin_auth(self, username: str) -> bool:
                return True

            def password_auth_supported(self) -> bool:
                return False

            def public_key_auth_supported(self) -> bool:
                return False

            def kbdint_auth_supported(self) -> bool:
                return True

            def get_kbdint_challenge(self, username: str, lang: str, submethods: str) -> Any:
                return "", "", "", [(cluster.prompt, True)]

            def validate_kbdint_response(self, username: str, responses: list[str]) -> bool:
                cluster.responses.append(list(responses))
                return list(responses) == [cluster.accept]

        key = asyncssh.generate_private_key("ssh-ed25519")
        return await asyncssh.create_server(
            Server,
            "127.0.0.1",
            0,
            server_host_keys=[key],
            process_factory=self._process,
            sftp_factory=lambda chan: asyncssh.SFTPServer(chan, chroot=str(self.root).encode()),
            encoding=None,
        )

    async def _process(self, process: Any) -> None:
        command = process.command or ""
        self.commands.append(command)
        argv = shlex.split(command)
        word = argv[0] if argv else ""
        if word == "true":
            process.exit(0)
        elif word == "echo":
            process.stdout.write((" ".join(argv[1:]) + "\n").encode())
            process.exit(0)
        elif word == "cat":
            data = await process.stdin.read()
            process.stdout.write(data)
            process.exit(0)
        elif word == "sleep":
            await asyncio.sleep(float(argv[1]))
            process.exit(0)
        else:
            process.stderr.write(f"{word}: command not found\n".encode())
            process.exit(127)

    def drop(self) -> None:
        """Close every client connection, as a lapsed link does."""

        async def close() -> None:
            for conn in self.connections:
                conn.close()

        self._call(close())

    def close(self) -> None:
        async def stop() -> None:
            self.server.close()
            await self.server.wait_closed()

        try:
            self._call(stop(), timeout=5)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(5)


def _config(**updates: Any) -> ComputeConfig:
    values: dict[str, Any] = {
        "kind": "slurm-ssh",
        "host": "127.0.0.1",
        "user": "someone",
        "remote_root": "/autoacem",
        "transport": "asyncssh",
    }
    values.update(updates)
    return ComputeConfig(**values)


class Holder:
    """``hold_login`` on its own thread, as the login window runs it."""

    def __init__(self, config: ComputeConfig, port: int, **kwargs: Any) -> None:
        self.said: list[str] = []
        self.code: int | None = None
        self.error: BaseException | None = None
        options = {"port": port, "known_hosts": None, "config": None, "client_keys": [], "agent_path": None}

        def run() -> None:
            try:
                self.code = asyncio.run(
                    hold_login(config, say=self.said.append, connect_options=options, **kwargs)
                )
            except BaseException as exc:  # noqa: BLE001 — the test reads it
                self.error = exc

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def wait_held(self, config: ComputeConfig, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.error is not None:
                raise self.error
            if held_login_status(config.host, config.user) is not None:
                return
            time.sleep(0.05)
        raise AssertionError(f"the login was not held within {timeout} s: {self.said}")

    def join(self, timeout: float = 20.0) -> None:
        self.thread.join(timeout)
        assert not self.thread.is_alive(), "the holder did not end"


@pytest.fixture
def login_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    where = tmp_path / "logins"
    monkeypatch.setenv(LOGIN_DIR_ENV, str(where))
    return where


@pytest.fixture
def cluster(tmp_path: Path) -> Iterator[FakeCluster]:
    root = tmp_path / "cluster"
    root.mkdir()
    fake = FakeCluster(root)
    yield fake
    fake.close()


@pytest.fixture
def held(cluster: FakeCluster, login_dir: Path) -> Iterator[tuple[FakeCluster, ComputeConfig, Holder]]:
    config = _config(duo_answer="1")
    holder = Holder(config, cluster.port)
    holder.wait_held(config)
    yield cluster, config, holder
    if holder.thread.is_alive():
        HeldTransport(config.host, user=config.user).logout()
        holder.join()


def test_one_duo_answer_then_every_command_rides_the_held_login(
    held: tuple[FakeCluster, ComputeConfig, Holder],
) -> None:
    cluster, config, holder = held
    transport = HeldTransport(config.host, user=config.user)
    assert cluster.responses == [["1"]]
    assert any("approve the request on your phone" in line for line in holder.said)

    hello = transport.run(["echo", "hello", "world"])
    assert (hello.returncode, hello.stdout) == (0, b"hello world\n")
    echoed = transport.run(["cat"], input=b"\x00binary\xff")
    assert echoed.stdout == b"\x00binary\xff"
    # No input is an empty stdin: a command that reads it ends, it does not wait for EOF.
    drained = transport.run(["cat"], timeout=5)
    assert (drained.returncode, drained.stdout) == (0, b"")
    missing = transport.run(["sbatch-not-here"])
    assert missing.returncode == 127 and b"command not found" in missing.stderr
    for _ in range(3):
        assert transport.run(["true"]).returncode == 0
    # Five commands, still the one login: Duo was asked once.
    assert cluster.responses == [["1"]]


def test_a_slow_command_is_a_timeout_sentence_and_the_login_survives_it(
    held: tuple[FakeCluster, ComputeConfig, Holder],
) -> None:
    _cluster, config, _holder = held
    transport = HeldTransport(config.host, user=config.user)
    with pytest.raises(ComputeError, match="timed out after 0.3 s"):
        transport.run(["sleep", "5"], timeout=0.3)
    assert transport.run(["true"]).returncode == 0


def test_uploads_and_downloads_go_over_sftp_as_rsync_copied_them(
    held: tuple[FakeCluster, ComputeConfig, Holder], tmp_path: Path
) -> None:
    cluster, config, _holder = held
    transport = HeldTransport(config.host, user=config.user)
    local = tmp_path / "task"
    (local / "input" / "dataset").mkdir(parents=True)
    (local / "input" / "dataset" / "scan.raw").write_bytes(b"\x01" * 5000)
    (local / "input" / "params.yaml").write_text("niter: 30\n", encoding="utf-8")
    (local / "empty").mkdir()

    sent = transport.upload_tree(local, "/autoacem/sessions/s1/tasks/t1/")
    assert sent == 5000 + len("niter: 30\n")
    remote = cluster.root / "autoacem" / "sessions" / "s1" / "tasks" / "t1"
    assert (remote / "input" / "dataset" / "scan.raw").read_bytes() == b"\x01" * 5000
    assert (remote / "empty").is_dir()

    (remote / "output").mkdir()
    (remote / "output" / "model_iter0030.hdf5").write_bytes(b"model")
    back = tmp_path / "back"
    transport.download_files(
        "/autoacem/sessions/s1/tasks/t1", ["output/model_iter0030.hdf5", "input/params.yaml"], back
    )
    assert (back / "output" / "model_iter0030.hdf5").read_bytes() == b"model"
    assert (back / "input" / "params.yaml").read_text(encoding="utf-8") == "niter: 30\n"

    with pytest.raises(ComputeError, match="not a path inside"):
        transport.download_files("/autoacem/sessions/s1", ["../../etc/passwd"], back)


def test_a_bandwidth_cap_paces_the_upload(cluster: FakeCluster, login_dir: Path, tmp_path: Path) -> None:
    config = _config(duo_answer="1", bwlimit_mbit=1)  # 125 kB/s
    holder = Holder(config, cluster.port)
    holder.wait_held(config)
    local = tmp_path / "set"
    local.mkdir()
    (local / "frames.raw").write_bytes(b"\x02" * 50_000)
    transport = HeldTransport(config.host, user=config.user)
    started = time.monotonic()
    assert transport.upload_tree(local, "/autoacem/capped") == 50_000
    assert time.monotonic() - started >= 0.3  # 50 kB at 125 kB/s is 0.4 s
    assert (cluster.root / "autoacem" / "capped" / "frames.raw").read_bytes() == b"\x02" * 50_000
    transport.logout()
    holder.join()


def test_logout_ends_the_holder_and_takes_the_record_with_it(
    held: tuple[FakeCluster, ComputeConfig, Holder],
) -> None:
    _cluster, config, holder = held
    record = login_record_path(config.host, config.user)
    assert json.loads(record.read_text(encoding="utf-8"))["target"] == "someone@127.0.0.1"
    HeldTransport(config.host, user=config.user).logout()
    holder.join()
    assert holder.code == 0
    assert not record.exists()
    with pytest.raises(ComputeError, match="autoacem compute login"):
        HeldTransport(config.host, user=config.user).run(["true"])


def test_a_second_login_while_one_is_held_is_a_no_op(
    held: tuple[FakeCluster, ComputeConfig, Holder],
) -> None:
    cluster, config, _holder = held
    again = Holder(config, cluster.port)
    again.join()
    assert again.code == 0
    assert any("already held" in line for line in again.said)
    assert cluster.responses == [["1"]]  # no second Duo


def test_a_dropped_connection_ends_the_login_and_says_so(
    held: tuple[FakeCluster, ComputeConfig, Holder],
) -> None:
    cluster, config, holder = held
    cluster.drop()
    holder.join()
    assert holder.code == 1
    assert any("dropped" in line for line in holder.said)
    assert held_login_status(config.host, config.user) is None


def test_without_a_held_login_every_command_is_one_sentence_naming_the_fix(login_dir: Path) -> None:
    transport = HeldTransport("cluster.example.org", user="someone")
    with pytest.raises(ComputeError, match=r"run `autoacem compute login --config"):
        transport.run(["true"])
    cluster = SlurmOverSsh(_config(host="cluster.example.org", remote_root="/nfs/x/autoacem"))
    assert isinstance(cluster.transport, HeldTransport)
    with pytest.raises(ComputeError, match="autoacem compute login"):
        cluster.connect()


def test_a_stale_record_or_a_wrong_token_is_refused(
    held: tuple[FakeCluster, ComputeConfig, Holder], login_dir: Path
) -> None:
    _cluster, config, _holder = held
    record_path = login_record_path(config.host, config.user)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    forged = HeldTransport("forged", user="someone")
    login_record_path("forged", "someone").write_text(
        json.dumps({**record, "token": "not-the-token"}), encoding="utf-8"
    )
    with pytest.raises(ComputeError, match="without its token"):
        forged.run(["true"])
    login_record_path("forged", "someone").write_text(json.dumps({**record, "port": 1}), encoding="utf-8")
    with pytest.raises(ComputeError, match="autoacem compute login"):
        forged.run(["true"])


def test_a_password_prompt_is_never_answered(tmp_path: Path, login_dir: Path) -> None:
    root = tmp_path / "cluster"
    root.mkdir()
    fake = FakeCluster(root, prompt="Password: ", accept="hunter2")
    try:
        holder = Holder(_config(duo_answer="1"), fake.port, ask=lambda *_: "typed")
        holder.join()
        assert isinstance(holder.error, ComputeError)
        assert "never sends one" in str(holder.error)
        assert fake.responses == []  # nothing reached the server
    finally:
        fake.close()


def test_duo_with_no_answer_and_no_terminal_says_how_to_answer(cluster: FakeCluster, login_dir: Path) -> None:
    holder = Holder(_config(), cluster.port)
    holder.join()
    assert isinstance(holder.error, ComputeError)
    assert "duo_answer: 1" in str(holder.error)
    assert cluster.responses == []


def test_duo_at_the_terminal_takes_what_the_operator_types(cluster: FakeCluster, login_dir: Path) -> None:
    asked: list[tuple[str, bool]] = []

    def ask(name: str, instructions: str, prompt: str, echo: bool) -> str:
        asked.append((prompt, echo))
        return "1"

    config = _config()
    holder = Holder(config, cluster.port, ask=ask)
    holder.wait_held(config)
    assert asked == [(DUO_PROMPT_TEXT, True)]
    assert cluster.responses == [["1"]]
    HeldTransport(config.host, user=config.user).logout()
    holder.join()


def test_the_answerer_takes_duos_empty_info_challenge() -> None:
    answerer = DuoAnswerer(duo_answer="1", ask=None, say=lambda _text: None)
    assert asyncio.run(answerer("", "Success. Logging you in...", [])) == []


def test_the_transport_follows_the_config_and_auto_follows_the_os(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(make_transport(_config(transport="asyncssh")), HeldTransport)
    assert isinstance(make_transport(_config(transport="openssh")), OpenSshTransport)
    monkeypatch.setattr("autoacem.compute.config.os.name", "nt")
    assert _config(transport="auto").resolved_transport() == "asyncssh"
    monkeypatch.setattr("autoacem.compute.config.os.name", "posix")
    assert _config(transport="auto").resolved_transport() == "openssh"


@pytest.mark.parametrize("answer", ["1", "2", "push", "phone"])
def test_a_duo_option_is_a_valid_answer(answer: str) -> None:
    assert _config(duo_answer=answer).duo_answer == answer


@pytest.mark.parametrize("answer", ["123456", "hunter2", "", "sms"])
def test_a_passcode_or_anything_else_is_not(answer: str) -> None:
    with pytest.raises(ValueError, match="not a Duo option"):
        _config(duo_answer=answer)


def _site_yaml(tmp_path: Path, **compute: Any) -> Path:
    import yaml

    from compute_helpers import wave_config

    path = tmp_path / "site.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "t",
                "backend": wave_config().model_dump(mode="json"),
                "data": {"root": str(tmp_path / "data")},
                "compute": _config(**compute).model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )
    return path


def test_the_command_line_logs_out_of_a_held_login(
    held: tuple[FakeCluster, ComputeConfig, Holder], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoacem.cli import main

    _cluster, _config_held, holder = held
    assert main(["compute", "logout", "--config", str(_site_yaml(tmp_path))]) == 0
    assert "logged out of someone@127.0.0.1" in capsys.readouterr().out
    holder.join()
    assert main(["compute", "logout", "--config", str(_site_yaml(tmp_path))]) == 1
    assert "autoacem compute login" in capsys.readouterr().err


def test_the_command_line_refuses_a_passcode_as_the_duo_answer(
    tmp_path: Path, login_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoacem.cli import main

    code = main(["compute", "login", "--config", str(_site_yaml(tmp_path)), "--duo-answer", "123456"])
    assert code == 1
    assert "not a Duo option" in capsys.readouterr().err
