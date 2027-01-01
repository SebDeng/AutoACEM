"""The CEOS remote-scripting gateway's wire: JSON-RPC 2.0 over netstrings.

One request per TCP connection, framed as a netstring (``<len>:<body>,``), answered by one netstring.
This module frames a call and reads a reply, and nothing above that. What may be called, and when,
is ``backends/ceos.py``.
"""

from __future__ import annotations

import json
import socket
from typing import Any

#: JSON-RPC 2.0 "Method not found": what the gateway answers to any name it does not serve.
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
    """Frame ``body`` as a netstring."""
    return b"%d:%s," % (len(body), body)


def decode_netstring(buffer: bytes) -> tuple[bytes, bytes] | None:
    """Split one netstring off the front: ``(body, rest)``, or ``None`` when more bytes are needed.

    Raises ``CeosRpcProtocolError`` when the bytes cannot be a netstring, so a peer that speaks
    something else fails by name rather than by hanging until the socket times out.
    """
    head, sep, rest = buffer.partition(b":")
    if not sep:
        if len(head) > 12 or (head and not head.isdigit()):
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
    """One call over one connection; returns ``result``."""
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


__all__ = [
    "METHOD_NOT_FOUND",
    "CeosRpcError",
    "CeosRpcProtocolError",
    "call",
    "decode_netstring",
    "encode_netstring",
]
