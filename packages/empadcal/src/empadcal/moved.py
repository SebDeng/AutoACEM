"""Did the beam move during the scan?

A scan recorded while another device held the scan coils fills its file like any other, but every
frame is the same parked spot. With a parked beam the counts and the disc's centre of mass change
only with time, and a slow change is nearly constant within one row of blocks of the raster. A
specimen under a moving beam varies along the rows as well. So each map is averaged into 8 x 8
blocks, the mean of each block row is removed, and the variance left is compared with what the
frame-to-frame noise alone would leave. A score of 0 is noise only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BLOCKS = 8


@dataclass(frozen=True)
class Motion:
    """``verdict`` is "moved", "undecided", "no structure" or "no beam"."""

    verdict: str
    counts: float
    com_x: float
    com_y: float


def frame_maps(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts, and the centre of mass in x and y, of every frame; (slow, fast) each."""
    total, x, y = (np.zeros(data.shape[:2]) for _ in range(3))
    rows, cols = (np.arange(n) for n in data.shape[2:])
    for i, line in enumerate(data):
        frames = np.asarray(line, dtype=float)
        total[i] = frames.sum((1, 2))
        some = np.maximum(total[i], 1e-9)
        x[i] = frames.sum(1) @ cols / some
        y[i] = frames.sum(2) @ rows / some
    lit = total > 0.2 * np.percentile(total, 90)
    for m in (total, x, y):
        m[~lit] = np.median(m[lit]) if lit.any() else 0.0
    return total, x, y


def block_score(image: np.ndarray, blocks: int = BLOCKS) -> float:
    """The variance along the block rows over the noise's share of it, less 1."""
    b0, b1 = (n // blocks for n in image.shape)
    if not b0 or b1 < 2:
        raise ValueError(f"a scan of {image.shape} is too small for {blocks} x {blocks} blocks")
    means = image[: b0 * blocks, : b1 * blocks].reshape(blocks, b0, blocks, b1).mean((1, 3))
    left = means - means.mean(1, keepdims=True)
    noise = np.var(np.diff(image, axis=1)) / 2 / (b0 * b1) * (blocks - 1) / blocks
    return float(left.var() / noise - 1) if noise > 0 else 0.0


def beam_moved(data: np.ndarray, min_counts: float = 0.0) -> Motion:
    """Judge a scan. Frames that hold no more than ``min_counts`` have no beam in them."""
    total, x, y = frame_maps(data)
    if np.percentile(total, 90) <= min_counts:
        return Motion("no beam", 0.0, 0.0, 0.0)
    scores = [block_score(m) for m in (total, x, y)]
    top = max(scores)
    verdict = "moved" if top >= 1.5 else "no structure" if top < 0.5 else "undecided"
    return Motion(verdict, *scores)
