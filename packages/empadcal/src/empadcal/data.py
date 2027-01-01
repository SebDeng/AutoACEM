"""Reading a 4D scan: the EMPAD's raw file, its mean pattern, its disc and its virtual images."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import NoAnswer

#: The EMPAD writes 130 rows a frame; the last two hold no image.
EMPAD_ROWS, EMPAD_SIZE = 130, 128
#: Frames enough to find the bright-field disc.
DISC_FRAMES = 2000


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


def load_image(path: str | Path) -> np.ndarray:
    """A 2D image from a .npy file, as float."""
    image = np.load(path, allow_pickle=False)
    if image.ndim != 2:
        raise ValueError(f"{Path(path).name} holds {image.ndim} dimensions, an image has 2")
    return image.astype(float)


def mean_pattern(data: np.ndarray, most: int | None = None) -> np.ndarray:
    """The mean diffraction pattern; ``most`` takes only about that many frames over the scan."""
    frames = data.shape[0] * data.shape[1]
    every = 1 if most is None else max(1, int(np.ceil(np.sqrt(frames / most))))
    rows = [np.asarray(row[::every], dtype=float).mean(0) for row in data[::every]]
    return np.mean(rows, axis=0)


def find_disc(pattern: np.ndarray) -> Disc:
    """Centre and radius of the pixels brighter than half the pattern's bright level."""
    inside = pattern > 0.5 * np.percentile(pattern, 99.5)
    if not inside.any():
        raise NoAnswer("the pattern holds no bright-field disc")
    yy, xx = np.nonzero(inside)
    return Disc(float(yy.mean()), float(xx.mean()), float(np.sqrt(inside.sum() / np.pi)))


def from_centre(shape: tuple[int, int], disc: Disc) -> np.ndarray:
    """Each detector pixel's distance from the disc's centre, in pixels."""
    yy, xx = np.indices(shape, dtype=float)
    return np.hypot(yy - disc.y, xx - disc.x)


def dark_field(data: np.ndarray, beyond: float = 1.15) -> np.ndarray:
    """The counts of every frame outside ``beyond`` disc radii: the scan's annular dark field."""
    disc = find_disc(mean_pattern(data, DISC_FRAMES))
    outside = (from_centre(data.shape[2:], disc) > beyond * disc.radius).astype(np.float32).ravel()
    return np.stack([np.asarray(row).reshape(len(row), -1) @ outside for row in data]).astype(float)


def lit_frames(totals: np.ndarray) -> np.ndarray:
    """Which frames had the beam on; a blank that falls early leaves dark frames at the end."""
    return totals > 0.5 * np.median(totals)
