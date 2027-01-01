"""A greyscale PNG with the standard library, so that an agent can look at a reference and pick a pixel.

The picture is the frame pixel for pixel, in this package's convention: pixel (u, v) of the PNG is pixel (u, v)
of the frame. The contrast is stretched between the 0.5th and 99.5th percentiles.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def to_grey(image: np.ndarray) -> np.ndarray:
    """The frame as 8-bit grey, stretched between its 0.5th and 99.5th percentiles."""
    a = np.asarray(image, dtype=float)
    lo, hi = np.percentile(a, [0.5, 99.5])
    scaled = (a - lo) / max(float(hi - lo), 1e-12)
    return np.round(255.0 * np.clip(scaled, 0.0, 1.0)).astype(np.uint8)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def write_png(path: Path, grey: np.ndarray) -> Path:
    """Write an 8-bit greyscale image."""
    a = np.ascontiguousarray(grey, dtype=np.uint8)
    if a.ndim != 2:
        raise ValueError("a greyscale PNG is two-dimensional")
    h, w = a.shape
    raw = b"".join(b"\x00" + a[row].tobytes() for row in range(h))
    header = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    body = _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    path = Path(path)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + body)
    return path


def read_png(path: Path) -> np.ndarray:
    """Read back what :func:`write_png` wrote (8-bit grey, filter 0 only): for the tests."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        if kind == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(h, w + 1)
    if raw[:, 0].any():
        raise ValueError("a filter this reader does not know")
    return raw[:, 1:].copy()


__all__ = ["read_png", "to_grey", "write_png"]
