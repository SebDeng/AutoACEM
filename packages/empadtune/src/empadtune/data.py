"""Reading a 4D scan: the EMPAD's raw file, and the bright-field disc in it."""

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


def mean_pattern(data: np.ndarray, most: int = 2000) -> np.ndarray:
    """The mean diffraction pattern, over at most about ``most`` frames spread over the scan."""
    every = max(1, int(np.ceil(np.sqrt(data.shape[0] * data.shape[1] / most))))
    return np.asarray(data[::every, ::every], dtype=float).mean((0, 1))


def find_disc(pattern: np.ndarray) -> Disc:
    """Centre and radius of the pixels brighter than half the pattern's bright level."""
    inside = pattern > 0.5 * np.percentile(pattern, 99.5)
    yy, xx = np.nonzero(inside)
    return Disc(float(yy.mean()), float(xx.mean()), float(np.sqrt(inside.sum() / np.pi)))
