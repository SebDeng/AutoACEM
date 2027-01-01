"""The detector's noise power per electron, and the charge sharing it shows."""

from __future__ import annotations

import numpy as np

from .data import find_disc, summed


def noise_power(data: np.ndarray, adu_per_e: float, half_px: int = 30,
                bins: int = 25) -> tuple[np.ndarray, np.ndarray, float]:
    """Noise power per electron against frequency (cycles per px), and the mean electrons per px.

    Shot noise on an ideal detector is white: the power of (frame - mean frame) per electron is 1 at
    every frequency. Charge shared between pixels multiplies it by the squared transfer function.
    Read in a Hann-windowed box of ``2 half_px`` a side at the disc's centre.
    """
    disc = find_disc(summed(data))
    if np.sqrt(2) * half_px > disc.radius:
        raise ValueError(f"a box of half width {half_px} px does not fit in a disc of radius "
                         f"{disc.radius:.0f} px; use {int(disc.radius / np.sqrt(2))} or less")
    y, x = round(disc.y) - half_px, round(disc.x) - half_px
    box = data[:, :, y:y + 2 * half_px, x:x + 2 * half_px]
    frames = data.shape[0] * data.shape[1]
    mean = summed(box) / frames / adu_per_e
    window = np.outer(np.hanning(2 * half_px), np.hanning(2 * half_px))
    power = np.zeros(mean.shape)
    for row in box:
        f = np.fft.fft2((np.asarray(row, dtype=float) / adu_per_e - mean) * window)
        power += (np.abs(f) ** 2).sum(0)
    power /= frames * (mean * window**2).sum()
    k = np.hypot(*np.meshgrid(*[np.fft.fftfreq(2 * half_px)] * 2, indexing="ij"))
    edges = np.linspace(0, 0.5, bins + 1)
    use = k < 0.5
    which = np.digitize(k[use], edges) - 1
    count = np.maximum(np.bincount(which, minlength=bins), 1)
    return (edges[1:] + edges[:-1]) / 2, np.bincount(which, power[use], bins) / count, mean.mean()


def psf_std(k: np.ndarray, power: np.ndarray) -> float:
    """The std, px, of the Gaussian spread whose A exp(-(2 pi s k)^2) fits the power beyond k = 0.1.

    The level A is fitted too: below k = 0.1 the specimen adds power of its own.
    """
    use = (k >= 0.1) & (power > 0.02)
    if use.sum() < 3:
        raise ValueError("the noise power holds too few frequencies to fit")
    slope, _ = np.polyfit((2 * np.pi * k[use]) ** 2, np.log(power[use]), 1)
    return float(np.sqrt(max(-slope, 0.0)))
