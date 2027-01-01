"""Image-quality metrics, and the registry that makes them swappable.

The tuning loop is a shared step and a metric is an *argument* to ``hill_climb``,
so trying a different figure of merit is a one-word parameter change and not an
edit in every recipe.

That matters concretely. ``stigmate`` records that global normalized variance
is a weak A1 metric — a genuine fringe recovery improves it by only ~0.4%
because envelopes dominate, and at survey magnification anisotropic smearing
measured +5% for a 550 nm walk — and names a fringe-band (FFT ring) metric as
the real fix. With the registry, that fix is a new function here plus a
parameter, and it can be calibrated against the twin by itself.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def normalized_variance(data: np.ndarray) -> float:
    """Sharpness metric var / mean^2 — dose-insensitive to first order.

    Returns 0.0 for signal-free frames (mean <= 0) so callers never divide
    by zero on a blanked or empty view.
    """
    values = data.astype(np.float64)
    mean = float(values.mean())
    if mean <= 0.0:
        return 0.0
    return float(values.var()) / (mean * mean)


def edge_sharpness(data: np.ndarray) -> float:
    """RMS gradient magnitude, normalized by the mean.

    A second opinion for focus-like searches: it responds to edges rather than
    to global contrast, so it degrades differently from normalized variance
    when the view is dominated by a few bright particles.
    """
    values = data.astype(np.float64)
    mean = float(values.mean())
    if mean <= 0.0:
        return 0.0
    gy, gx = np.gradient(values)
    return float(np.sqrt(np.mean(gx * gx + gy * gy))) / mean


def relative_improvement(start: float, best: float) -> float:
    """(best - start) / start, the tuning recipes' signal test.

    A hill climb that walked far but improved its metric by ~nothing was
    climbing noise, not signal — at survey magnification one walked A1 to
    (-25, -100) nm for a fraction of a percent of "improvement" and kept
    it. Genuine focus/stigmation recoveries improve the metric by many
    percent to multiples.
    """
    if start <= 0.0:
        return float("inf") if best > 0.0 else 0.0
    return (best - start) / start


#: Name -> metric. A plan names the metric it wants; the name travels into the
#: run summary, so a recorded run says which figure of merit it climbed.
METRICS: dict[str, Callable[[np.ndarray], float]] = {
    "normalized_variance": normalized_variance,
    "edge_sharpness": edge_sharpness,
}


def metric(name: str) -> Callable[[np.ndarray], float]:
    """Look up a metric by name, failing with the list of what exists."""
    try:
        return METRICS[name]
    except KeyError:
        raise KeyError(
            f"unknown metric {name!r}; known metrics: {sorted(METRICS)}"
        ) from None


__all__ = [
    "METRICS",
    "edge_sharpness",
    "metric",
    "normalized_variance",
    "relative_improvement",
]
