"""What was read, drawn on the frame: a fit nobody has looked at is not a reading yet."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from .spots import Point

RED, YELLOW, GREEN, CYAN, MAGENTA = (
    (255, 0, 0), (255, 220, 0), (0, 255, 0), (0, 255, 255), (255, 0, 255))


def stretched(image: np.ndarray) -> np.ndarray:
    """The frame as RGB bytes on a logarithmic scale."""
    a = np.asarray(image, dtype=float)
    low, high = np.percentile(a, [1, 99.95])
    level = np.log1p(np.clip(a - low, 0, None)) / np.log1p(max(high - low, 1.0))
    return np.repeat((np.clip(level, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)


def circle(rgb: np.ndarray, centre: Point, radius: float, colour: tuple[int, int, int]) -> None:
    t = np.linspace(0, 2 * np.pi, max(16, min(int(8 * radius), 40000)))
    _dots(rgb, centre[0] + radius * np.sin(t), centre[1] + radius * np.cos(t), colour)


def line(rgb: np.ndarray, start: Point, step: Point, colour: tuple[int, int, int]) -> None:
    t = np.linspace(0, 1, int(2 * np.hypot(*step)) + 2)
    _dots(rgb, start[0] + t * step[0], start[1] + t * step[1], colour)


def _dots(rgb: np.ndarray, rows: np.ndarray, cols: np.ndarray, colour: tuple[int, int, int]) -> None:
    r, c = np.rint(rows).astype(int), np.rint(cols).astype(int)
    on = (r >= 0) & (c >= 0) & (r < rgb.shape[0]) & (c < rgb.shape[1])
    rgb[r[on], c[on]] = colour


def write_png(path: Path, rgb: np.ndarray) -> None:
    rows, cols, _ = rgb.shape
    lines = np.concatenate([np.zeros((rows, 1), np.uint8), rgb.reshape(rows, -1)], axis=1)
    chunks = ((b"IHDR", struct.pack(">IIBBBBB", cols, rows, 8, 2, 0, 0, 0)),
              (b"IDAT", zlib.compress(lines.tobytes(), 6)), (b"IEND", b""))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        for kind, body in chunks))
