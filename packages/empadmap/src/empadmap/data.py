"""Reading a 4D scan: the EMPAD's raw file, the bright-field disc, and the helpers the maps share."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The EMPAD writes 130 rows a frame; the last two hold no image.
EMPAD_ROWS, EMPAD_SIZE = 130, 128


@dataclass(frozen=True)
class Disc:
    """The bright-field disc on the detector, in pixels."""

    y: float
    x: float
    radius: float


def load_empad(path: str | Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    """An EMPAD raw file as (slow, fast, 128, 128), float32, mapped from disk.

    ``shape`` is (slow, fast); without it the file name must say ``scan_x<fast>_y<slow>``, as the
    EMPAD's own software writes it.
    """
    path = Path(path)
    if shape is None:
        found = re.search(r"scan_x(\d+)_y(\d+)", path.name)
        if not found:
            raise ValueError(f"{path.name} does not say its scan size; pass shape=(slow, fast)")
        shape = int(found.group(2)), int(found.group(1))
    want = shape[0] * shape[1] * EMPAD_ROWS * EMPAD_SIZE * 4
    if path.stat().st_size != want:
        raise ValueError(f"{path.name} holds {path.stat().st_size} bytes, a {shape} scan is {want}")
    frames = np.memmap(path, dtype=np.float32, mode="r")
    return frames.reshape(*shape, EMPAD_ROWS, EMPAD_SIZE)[:, :, :EMPAD_SIZE, :]


def summed(data: np.ndarray) -> np.ndarray:
    """The sum of every pattern, read one scan row at a time."""
    total = np.zeros(data.shape[2:])
    for row in data:
        total += np.asarray(row, dtype=float).sum(0)
    return total


def find_disc(pattern: np.ndarray) -> Disc:
    """Centre and radius of the pixels brighter than half the pattern's bright level.

    The bright level is the 99.5th percentile, so the disc must cover more than about 1 % of the
    detector (a radius over 7 px of 128). A smaller one needs `centre_of_disc`.
    """
    inside = pattern > 0.5 * np.percentile(pattern, 99.5)
    if not inside.any():
        raise ValueError("the pattern holds no disc")
    yy, xx = np.nonzero(inside)
    return Disc(float(yy.mean()), float(xx.mean()), float(np.sqrt(inside.sum() / np.pi)))


def centre_of_disc(pattern: np.ndarray, radius: float) -> tuple[float, float]:
    """The centre of a disc of known radius: where it catches most, then its centre of mass."""
    size = np.array(pattern.shape)
    disc = np.hypot(*np.meshgrid(*[np.fft.fftfreq(n) * n for n in size], indexing="ij")) <= radius
    caught = np.fft.irfft2(np.fft.rfft2(pattern) * np.fft.rfft2(disc), s=pattern.shape)
    y, x = np.unravel_index(np.argmax(caught), pattern.shape)
    dim = pattern[pattern < pattern.mean()]
    above = np.clip(pattern - (np.median(dim) if dim.size else pattern.mean()), 0, None)
    for _ in range(3):
        w = above * (polar(pattern.shape, y, x)[0] <= radius + 1)
        if not w.any():
            raise ValueError("the pattern holds no disc")
        yy, xx = np.indices(pattern.shape)
        y, x = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
    return y, x


def polar(shape: tuple[int, int], y: float, x: float) -> tuple[np.ndarray, np.ndarray]:
    """Radius (px) and azimuth (rad) of every detector pixel about (y, x)."""
    yy, xx = np.indices(shape)
    return np.hypot(yy - y, xx - x), np.arctan2(yy - y, xx - x)


def edge_radius(shape: tuple[int, int], disc: Disc) -> float:
    """The largest circle about the disc's centre that the detector holds, in pixels."""
    return min(disc.y, disc.x, shape[0] - 1 - disc.y, shape[1] - 1 - disc.x)


def smooth(img: np.ndarray, std: float) -> np.ndarray:
    """A Gaussian blur of ``std`` px over the last two axes, periodic at the edges."""
    ky = np.fft.fftfreq(img.shape[-2])[:, None]
    kx = np.fft.fftfreq(img.shape[-1])[None, :]
    blur = np.exp(-2 * (np.pi * std) ** 2 * (kx**2 + ky**2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * blur))


def components(mask: np.ndarray) -> list[np.ndarray]:
    """The 4-connected components of a boolean map, each an (n, 2) array of (row, col)."""
    left = np.array(mask, dtype=bool)
    out = []
    for start in zip(*np.nonzero(mask), strict=True):
        if not left[start]:
            continue
        left[start] = False
        stack, points = [start], []
        while stack:
            r, c = stack.pop()
            points.append((r, c))
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and left[rr, cc]:
                    left[rr, cc] = False
                    stack.append((rr, cc))
        out.append(np.array(points, dtype=int))
    return out


def wavelength_a(kv: float) -> float:
    """The electron's relativistic wavelength in angstrom at ``kv`` kilovolts."""
    volts = kv * 1e3
    return 12.2643 / float(np.sqrt(volts * (1 + 0.97847e-6 * volts)))
