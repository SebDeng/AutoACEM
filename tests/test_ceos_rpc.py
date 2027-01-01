"""The CEOS gateway transport against a fake gateway on loopback — no column.

The fake speaks what the gateway speaks: one netstring-framed JSON-RPC 2.0
request per connection, ``getInfo`` answered with a reply of the gateway's
shape and invented values, every other name refused with -32601.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from autoacem.adapters import ceos_rpc
from autoacem.adapters.ceos_rpc import (
    METHOD_NOT_FOUND,
    CeosInfo,
    CeosRpcError,
    CeosRpcProtocolError,
    decode_netstring,
    encode_netstring,
)
from autoacem.cli import main
from autoacem.config import load_config

# An invented reply of the gateway's shape.
GET_INFO_REPLY = {
    "host": "192.0.2.10",
    "mode": "STEM",
    "version": "v0.0-0-g0000000",
    "kernelProtocolVersion": [1, 0, 0],
    "currentSetting": "EXAMPLE@300KV",
    "currentLabel": "EXAMPLE",
    "measurementRange": {
        "C1": 5.0e-06,
        "A1": 5.0e-06,
        "We": 5.0e-08,
        "A2": 1.0e-03,
        "B2": 5.0e-04,
    },
    "kernelVariant": "EXAMPLECOR",
    "correctorType": "EXAMPLECOR",
    "kernelVersion": "1-2-3",
    "kernelHexVersion": 66051,
}

_NOT_FOUND_TYPE = "<class 'MethodNotFoundException'>"


class FakeGateway:
    """A stand-in JSON-RPC server: getInfo only, everything else -32601."""

    def __init__(self) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        self.calls: list[dict] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                buffer = b""
                while decode_netstring(buffer) is None:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buffer += chunk
                frame = decode_netstring(buffer)
                if frame is None:
                    continue
                request = json.loads(frame[0])
                self.calls.append(request)
                if request["method"] == "getInfo":
                    reply = {"jsonrpc": "2.0", "result": GET_INFO_REPLY, "id": request["id"]}
                else:
                    unknown = request["method"]
                    reply = {
                        "jsonrpc": "2.0",
                        "error": {
                            "code": METHOD_NOT_FOUND,
                            "message": "Method not found",
                            "data": {
                                "type": _NOT_FOUND_TYPE,
                                "message": f'Method "{unknown}" is unknown',
                            },
                        },
                        "id": request["id"],
                    }
                conn.sendall(encode_netstring(json.dumps(reply).encode()))

    def close(self) -> None:
        self.sock.close()


@pytest.fixture
def gateway() -> Iterator[FakeGateway]:
    g = FakeGateway()
    try:
        yield g
    finally:
        g.close()


def test_netstring_round_trip_and_partial_frames() -> None:
    body = b'{"jsonrpc": "2.0"}'
    wire = encode_netstring(body)
    assert wire == b"18:" + body + b","
    assert decode_netstring(wire[:5]) is None
    assert decode_netstring(wire[:-1]) is None
    assert decode_netstring(wire + b"tail") == (body, b"tail")


def test_netstring_refuses_what_is_not_one() -> None:
    with pytest.raises(CeosRpcProtocolError):
        decode_netstring(b"HTTP/1.1 200 OK\r\n")
    with pytest.raises(CeosRpcProtocolError):
        decode_netstring(b"2:ab;")


def test_get_info_parses_the_reply(gateway: FakeGateway) -> None:
    info = ceos_rpc.get_info("127.0.0.1", gateway.port)
    assert info.corrector_type == "EXAMPLECOR"
    assert info.kernel_version == "1-2-3"
    assert info.host == "192.0.2.10"
    assert info.mode == "STEM"
    assert info.current_setting == "EXAMPLE@300KV"
    assert info.measurement_range_m["A1"] == pytest.approx(5e-6)
    assert info.raw["kernelHexVersion"] == 66051
    assert "EXAMPLECOR kernel 1-2-3" in info.summary()
    assert gateway.calls == [{"jsonrpc": "2.0", "id": 1, "method": "getInfo", "params": {}}]


def test_unknown_method_is_a_named_error(gateway: FakeGateway) -> None:
    with pytest.raises(CeosRpcError) as excinfo:
        ceos_rpc.call("127.0.0.1", gateway.port, "autoacem.probe.unknownMethod")
    assert excinfo.value.code == METHOD_NOT_FOUND
    assert "unknownMethod" in str(excinfo.value.data)


def test_info_from_a_non_object_is_a_protocol_error() -> None:
    with pytest.raises(CeosRpcProtocolError):
        CeosInfo.from_reply([1, 2, 3])


def _write_config(tmp_path: Path, port: int) -> Path:
    cfg = tmp_path / "site.yaml"
    root = (tmp_path / "out").as_posix()
    cfg.write_text(
        "name: twin-with-corrector\n"
        "backend:\n  kind: twin\n"
        f'data:\n  root: "{root}"\n'
        f"corrector:\n  kind: ceos-rpc\n  host: 127.0.0.1\n  port: {port}\n",
        encoding="utf-8",
    )
    return cfg


def test_config_names_the_gateway(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path, 7072))
    assert cfg.corrector is not None
    assert (cfg.corrector.host, cfg.corrector.port) == ("127.0.0.1", 7072)
    assert cfg.corrector.timeout_s == 5.0


def test_config_without_a_gateway_has_none(tmp_path: Path) -> None:
    cfg = tmp_path / "site.yaml"
    root = (tmp_path / "o").as_posix()
    cfg.write_text(f'name: t\nbackend:\n  kind: twin\ndata:\n  root: "{root}"\n', encoding="utf-8")
    assert load_config(cfg).corrector is None


def test_doctor_reports_the_gateway(
    tmp_path: Path, gateway: FakeGateway, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["doctor", "--config", str(_write_config(tmp_path, gateway.port))])
    out = capsys.readouterr().out
    assert rc == 0
    line = next(ln for ln in out.splitlines() if "CEOS RPC gateway" in ln)
    assert line.startswith("[ OK ]")
    assert "EXAMPLECOR kernel 1-2-3" in line
    assert "A1 5e-06 m" in line


def test_doctor_fails_the_row_when_the_gateway_is_down(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    free_port = probe.getsockname()[1]
    probe.close()
    rc = main(["doctor", "--config", str(_write_config(tmp_path, free_port))])
    out = capsys.readouterr().out
    assert rc == 1
    line = next(ln for ln in out.splitlines() if "CEOS RPC gateway" in ln)
    assert line.startswith("[FAIL]")
