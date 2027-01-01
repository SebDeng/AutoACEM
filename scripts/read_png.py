"""A dependency-free 8-bit PNG reader, the counterpart to src/autoacem/png.py.

png.py writes, this module reads, and neither needs an imaging library. It
parses the chunks, inflates the IDAT stream, undoes the five per-scanline
filters, and hands back a numpy array. Grayscale, RGB and their alpha variants
at 8 bits, no interlacing - which is what a screenshot and a micrograph are.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png(path: str) -> np.ndarray:
    """(height, width, channels) uint8. Raises on anything it cannot honestly decode."""
    with open(path, "rb") as fh:
        blob = fh.read()
    if blob[:8] != _SIGNATURE:
        raise ValueError(f"{path}: not a PNG")
    pos = 8
    header = None
    idat = bytearray()
    palette = None
    while pos < len(blob):
        (length,) = struct.unpack(">I", blob[pos:pos + 4])
        tag = blob[pos + 4:pos + 8]
        data = blob[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", data)
        elif tag == b"PLTE":
            palette = np.frombuffer(data, np.uint8).reshape(-1, 3)
        elif tag == b"IDAT":
            idat += data
        elif tag == b"IEND":
            break
    if header is None:
        raise ValueError(f"{path}: no IHDR")
    width, height, depth, colour, _comp, _filt, interlace = header
    if depth != 8:
        raise ValueError(f"{path}: {depth}-bit PNG; this reader does 8")
    if interlace:
        raise ValueError(f"{path}: interlaced; this reader does not deinterlace")
    if colour not in _CHANNELS:
        raise ValueError(f"{path}: colour type {colour}")

    nch = _CHANNELS[colour]
    stride = width * nch
    raw = zlib.decompress(bytes(idat))
    out = np.zeros((height, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    at = 0
    for row in range(height):
        ftype = raw[at]
        line = np.frombuffer(raw[at + 1:at + 1 + stride], np.uint8).astype(np.int32).copy()
        at += 1 + stride
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(nch, stride):
                line[i] = (line[i] + line[i - nch]) & 0xFF
        elif ftype == 2:
            line = (line + prev) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = line[i - nch] if i >= nch else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = line[i - nch] if i >= nch else 0
                c = prev[i - nch] if i >= nch else 0
                line[i] = (line[i] + _paeth(int(a), int(prev[i]), int(c))) & 0xFF
        else:
            raise ValueError(f"{path}: filter type {ftype} on row {row}")
        out[row] = line.astype(np.uint8)
        prev = line
    pixels = out.reshape(height, width, nch)
    if colour == 3:
        if palette is None:
            raise ValueError(f"{path}: palette colour type with no PLTE")
        return palette[pixels[:, :, 0]]
    return pixels


def to_gray(pixels: np.ndarray) -> np.ndarray:
    """Luma, float64 in 0..255. Alpha is dropped, not composited."""
    if pixels.ndim == 2:
        return pixels.astype(np.float64)
    if pixels.shape[2] == 1:
        return pixels[:, :, 0].astype(np.float64)
    rgb = pixels[:, :, :3].astype(np.float64)
    return rgb @ np.array([0.2126, 0.7152, 0.0722])
