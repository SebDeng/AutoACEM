"""Virtual bright-field, dark-field and total maps of a scan, and the pattern of a scan window."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Disc, centre_of_disc, find_disc, polar, summed


@dataclass(frozen=True)
class VirtualMaps:
    """Counts per scan position, in the file's units, and where they were counted."""

    bright: np.ndarray
    dark: np.ndarray
    total: np.ndarray
    mean_pattern: np.ndarray
    brightest_pixel: float
    disc: Disc


def virtual_maps(data: np.ndarray, bf_radius_px: float | None = None,
                 df_outer_px: float = 60.0) -> VirtualMaps:
    """Counts inside the bright-field disc, in the annulus around it, and over the detector.

    Without ``bf_radius_px`` the disc is found at half its bright level; with it, where a disc of
    that radius catches most, which is what a nanobeam's disc of a few pixels needs. The annulus
    starts 1.5 px outside the disc.
    """
    mean = summed(data) / (data.shape[0] * data.shape[1])
    disc = find_disc(mean) if bf_radius_px is None else Disc(
        *centre_of_disc(mean, bf_radius_px), bf_radius_px)
    r, _ = polar(mean.shape, disc.y, disc.x)
    inside = r <= disc.radius
    annulus = (r > disc.radius + 1.5) & (r < df_outer_px)
    out = np.zeros((3, *data.shape[:2]))
    top = -np.inf
    for i, row in enumerate(data):
        row = np.asarray(row, dtype=float)
        out[:, i] = row[:, inside].sum(1), row[:, annulus].sum(1), row.sum((1, 2))
        top = max(top, float(row.max()))
    return VirtualMaps(*out, mean, top, disc)


def window_pattern(data: np.ndarray, rows: tuple[int, int], cols: tuple[int, int]) -> np.ndarray:
    """The summed pattern of scan rows [r0, r1) and columns [c0, c1): one particle's diffraction."""
    window = data[rows[0]:rows[1], cols[0]:cols[1]]
    if window.size == 0:
        raise ValueError(f"the window {rows} x {cols} holds no position of {data.shape[:2]}")
    return summed(window)
