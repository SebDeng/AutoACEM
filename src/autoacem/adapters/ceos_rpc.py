"""The CEOS remote-scripting gateway: JSON-RPC 2.0 over netstrings.

The corrector's remote-scripting service answers JSON-RPC 2.0: one request per
TCP connection, framed as a netstring (``<len>:<body>,``), answered by one
netstring. Two public clients, asyncroscopy's ``corrector_ceos.py`` and LBNL's
BEACON, speak the same wire. The gateway's address belongs in
``configs/local/``.

This module is the transport and nothing above it. It knows how to frame a
call and read a reply, and it exposes ``get_info`` because that is the one
method that reads without measuring or writing. ``correctAberration``,
``measureC1A1`` and ``acquireTableau`` are deliberately not wrapped here: the
first writes to the corrector and the other two drive the column. The layer
that calls them is ``autoacem.corrector`` (DESIGN §3.31), behind its own checks
and a ledger of every write, not a helper a doctor or a script can reach
for by accident.
"""

from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from typing import Any

#: JSON-RPC 2.0 "Method not found" — what the gateway answers to any name it
#: does not serve. Named so a caller can tell "the gateway is not a CEOS
#: gateway" from "the gateway is one and refused this".
METHOD_NOT_FOUND = -32601

_MAX_REPLY_BYTES = 16 * 1024 * 1024


class CeosRpcError(RuntimeError):
    """The gateway answered with a JSON-RPC error object."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"CEOS RPC error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class CeosRpcProtocolError(RuntimeError):
    """The peer did not speak netstring-framed JSON-RPC 2.0."""


def encode_netstring(body: bytes) -> bytes:
    """Frame ``body`` as a netstring: ``<decimal length>:<body>,``."""
    return b"%d:%s," % (len(body), body)


def decode_netstring(buffer: bytes) -> tuple[bytes, bytes] | None:
    """Split one complete netstring off the front of ``buffer``.

    Returns ``(body, rest)`` when a whole frame is present, ``None`` when more
    bytes are needed. Raises ``CeosRpcProtocolError`` when the bytes cannot be
    a netstring at all — a non-digit before the colon, or a missing trailing
    comma — so a peer that is not this protocol fails by name rather than by
    hanging until the socket timeout.
    """
    head, sep, rest = buffer.partition(b":")
    if not sep:
        if len(head) > 12 or not head.isdigit() and head:
            raise CeosRpcProtocolError(f"not a netstring: {buffer[:32]!r}")
        return None
    if not head.isdigit():
        raise CeosRpcProtocolError(f"not a netstring: {buffer[:32]!r}")
    length = int(head)
    if len(rest) < length + 1:
        return None
    body, trailer = rest[:length], rest[length : length + 1]
    if trailer != b",":
        raise CeosRpcProtocolError(f"netstring missing its trailing comma: {trailer!r}")
    return body, rest[length + 1 :]


def call(
    host: str,
    port: int,
    method: str,
    params: dict[str, Any] | list[Any] | None = None,
    *,
    timeout_s: float = 5.0,
    request_id: int = 1,
) -> Any:
    """One JSON-RPC 2.0 call over one TCP connection; returns ``result``.

    Raises ``CeosRpcError`` for a JSON-RPC error reply, ``CeosRpcProtocolError``
    for a reply that is not netstring-framed JSON-RPC, and the socket's own
    ``OSError``/``TimeoutError`` for a gateway that is not there.
    """
    request = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": {} if params is None else params,
    }
    wire = encode_netstring(json.dumps(request).encode("utf-8"))
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.sendall(wire)
        buffer = b""
        while True:
            frame = decode_netstring(buffer)
            if frame is not None:
                body, _rest = frame
                break
            chunk = sock.recv(65536)
            if not chunk:
                raise CeosRpcProtocolError(
                    f"gateway closed the connection after {len(buffer)} bytes without a reply"
                )
            buffer += chunk
            if len(buffer) > _MAX_REPLY_BYTES:
                raise CeosRpcProtocolError("reply exceeds the 16 MiB frame limit")
    try:
        reply = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CeosRpcProtocolError(f"reply body is not JSON: {body[:64]!r}") from exc
    if not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0":
        raise CeosRpcProtocolError(f"reply is not JSON-RPC 2.0: {reply!r}")
    if "error" in reply:
        error = reply["error"] or {}
        raise CeosRpcError(
            int(error.get("code", 0)), str(error.get("message", "")), error.get("data")
        )
    if reply.get("id") != request_id:
        raise CeosRpcProtocolError(f"reply id {reply.get('id')!r} is not ours ({request_id})")
    return reply.get("result")


@dataclass(frozen=True)
class CeosInfo:
    """What ``getInfo`` says about the corrector behind the gateway.

    Field names follow the reply's keys. Keys this class does not name stay
    available in ``raw``.
    """

    host: str
    mode: str
    version: str
    corrector_type: str
    kernel_version: str
    current_setting: str
    current_label: str
    measurement_range_m: dict[str, float]
    raw: dict[str, Any]

    @classmethod
    def from_reply(cls, result: Any) -> CeosInfo:
        if not isinstance(result, dict):
            raise CeosRpcProtocolError(f"getInfo result is not an object: {result!r}")
        ranges = result.get("measurementRange") or {}
        return cls(
            host=str(result.get("host", "")),
            mode=str(result.get("mode", "")),
            version=str(result.get("version", "")),
            corrector_type=str(result.get("correctorType", "")),
            kernel_version=str(result.get("kernelVersion", "")),
            current_setting=str(result.get("currentSetting", "")),
            current_label=str(result.get("currentLabel", "")),
            measurement_range_m={str(k): float(v) for k, v in dict(ranges).items()},
            raw=dict(result),
        )

    def summary(self) -> str:
        """One line for a status bar or a doctor row."""
        return (
            f"{self.corrector_type or 'corrector'} kernel {self.kernel_version or '?'} "
            f"(gateway {self.version or '?'}) at {self.host or '?'}, "
            f"mode {self.mode or '?'}, setting {self.current_setting or '?'}"
            f"{f' [{self.current_label}]' if self.current_label else ''}"
        )


def get_info(host: str, port: int, *, timeout_s: float = 5.0) -> CeosInfo:
    """``getInfo`` — the gateway's one read-only method. Measures nothing, writes nothing."""
    return CeosInfo.from_reply(call(host, port, "getInfo", timeout_s=timeout_s))


__all__ = [
    "METHOD_NOT_FOUND",
    "CeosInfo",
    "CeosRpcError",
    "CeosRpcProtocolError",
    "call",
    "decode_netstring",
    "encode_netstring",
    "get_info",
]
