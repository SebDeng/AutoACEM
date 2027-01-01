"""Minimal dependency-free 8-bit PNG writer (grayscale, and RGB for colormapped views).

The service layer needs frame previews in the browser and nothing else, so the
encoder is deliberately tiny: percentile-stretch to uint8, then emit the PNG
byte stream (IHDR color type 0, filter 0 per scanline, one IDAT, IEND) with
stdlib ``struct`` + ``zlib`` instead of pulling in an imaging dependency.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MID_GRAY = 128


def _chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def to_png_gray8(
    array_2d: np.ndarray,
    *,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
) -> bytes:
    """Percentile-stretch a 2-D numeric array to uint8 and encode it as PNG.

    Values at or below the low percentile map to 0, at or above the high
    percentile to 255. A constant (or otherwise stretch-less) image renders as
    uniform mid-gray rather than dividing by zero.
    """
    arr = np.asarray(array_2d)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("cannot encode an empty array")

    values = arr.astype(np.float64, copy=False)
    low = float(np.percentile(values, low_percentile))
    high = float(np.percentile(values, high_percentile))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        stretched = np.full(arr.shape, _MID_GRAY, dtype=np.uint8)
    else:
        normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
        stretched = (normalized * 255.0 + 0.5).astype(np.uint8)
    return encode_png_gray8(stretched)


def encode_png_gray8(array_uint8: np.ndarray) -> bytes:
    """Encode a 2-D uint8 array as PNG bytes, value-for-value.

    The raw entry point for callers that own their normalization — the
    survey-map SVG maps every tile through the map's global levels, so a
    per-tile restretch here would break brightness consistency across tiles.
    """
    stretched = np.asarray(array_uint8)
    if stretched.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {stretched.shape}")
    if stretched.size == 0:
        raise ValueError("cannot encode an empty array")
    if stretched.dtype != np.uint8:
        raise ValueError(f"expected uint8, got {stretched.dtype}")

    height, width = stretched.shape
    # Filter type 0 (None) prepended to every scanline.
    scanlines = np.empty((height, width + 1), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = stretched

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(scanlines.tobytes())
    return (
        _PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def encode_png_rgb8(array_uint8: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array as an RGB PNG (color type 2), value-for-value.

    For a frame already put through a colormap — what the console sends Claude
    is what the operator sees, false colour included.
    """
    rgb = np.asarray(array_uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) array, got shape {rgb.shape}")
    if rgb.size == 0:
        raise ValueError("cannot encode an empty array")
    if rgb.dtype != np.uint8:
        raise ValueError(f"expected uint8, got {rgb.dtype}")
    height, width, _ = rgb.shape
    scanlines = np.empty((height, width * 3 + 1), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = rgb.reshape(height, width * 3)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(scanlines.tobytes())
    return (
        _PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


__all__ = ["encode_png_gray8", "encode_png_rgb8", "to_png_gray8"]
