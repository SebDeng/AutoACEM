"""The eucentric height's match: where a patch of one frame went in another. The reference
``autoacem.trial.height`` is checked against.

A specimen dZ off the tilt axis moves about 2 dZ sin(A) between frames at alpha = +A and -A. The
camera's afterglow stays still between frames, so a small patch is matched, not the whole frame.
"""
from __future__ import annotations

import numpy as np


def smooth(a: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    x = np.arange(-6, 7)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, a.astype(float))
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, a)


def match(a: np.ndarray, b: np.ndarray, cx: int, cy: int, half: int, reach: int) -> tuple[float, float, float]:
    """Where a's patch at (cx, cy) went in b, by normalised cross-correlation: (dx, dy, score), parabola-refined."""
    t = a[cy - half : cy + half, cx - half : cx + half]
    t = (t - t.mean()) / (t.std() + 1e-9)
    scores = np.full((2 * reach + 1, 2 * reach + 1), -2.0)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            y0, x0 = cy - half + dy, cx - half + dx
            if y0 < 0 or x0 < 0 or y0 + 2 * half > b.shape[0] or x0 + 2 * half > b.shape[1]:
                continue
            w = b[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
            scores[dy + reach, dx + reach] = float(((w - w.mean()) / (w.std() + 1e-9) * t).mean())
    j, i = np.unravel_index(np.argmax(scores), scores.shape)

    def refine(lo: float, mid: float, hi: float) -> float:
        d = lo - 2 * mid + hi
        return 0.0 if d >= 0 else 0.5 * (lo - hi) / d

    fx = refine(scores[j, i - 1], scores[j, i], scores[j, i + 1]) if 0 < i < 2 * reach else 0.0
    fy = refine(scores[j - 1, i], scores[j, i], scores[j + 1, i]) if 0 < j < 2 * reach else 0.0
    return i - reach + fx, j - reach + fy, float(scores[j, i])
