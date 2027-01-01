"""Lattice spacing and defocus from a crystal's shadow fringes.

A probe out of focus by df draws lattice planes of spacing d as fringes of period
P = d / (|df| x angle per pixel) in the bright-field disc. Move the probe by s and the fringes move
by g . s cycles, whatever the defocus. So the phase of one fringe frequency, read in every frame, is
a plane wave over the scan with the crystal's own g, sampled at the scan step: it gives d, and P
then gives |df|, without the objective's calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Disc, polar, smooth

#: The spectrum is read on a grid this many times finer than the box gives.
PAD = 8


@dataclass(frozen=True)
class Peak:
    """A fringe frequency in the disc (cycles per px), and its height over the band's median."""

    qy: float
    qx: float
    contrast: float

    @property
    def period_px(self) -> float:
        return float(1 / np.hypot(self.qy, self.qx))

    @property
    def angle_deg(self) -> float:
        """The direction the fringes repeat along, from the detector's columns towards its rows."""
        return float(np.degrees(np.arctan2(self.qy, self.qx)) % 180)


@dataclass(frozen=True)
class Track:
    """The fringes' motion over the scan, and every (d, |df|) it allows."""

    peak: Peak
    positions: int
    cycles_per_step: tuple[float, float]
    coherence: float
    contrast: float
    aliases: list[dict]


def _boxes(data: np.ndarray, disc: Disc, keep: np.ndarray) -> np.ndarray:
    """The square inside 0.65 of the disc, its smooth background removed, Hann-windowed."""
    h = int(0.65 * disc.radius / np.sqrt(2))
    if h < 8:
        raise ValueError(f"a disc of radius {disc.radius:.0f} px is too small to hold fringes")
    y, x = round(disc.y) - h, round(disc.x) - h
    window = np.outer(np.hanning(2 * h), np.hanning(2 * h))
    out = np.empty((int(keep.sum()), 2 * h, 2 * h), np.float32)
    done = 0
    for row, use in zip(data, keep, strict=True):
        if use.any():
            cut = np.asarray(row[use, y:y + 2 * h, x:x + 2 * h], dtype=float)
            out[done:done + len(cut)] = (cut - smooth(cut, 6.0)) * window
            done += len(cut)
    return out


def _peak(boxes: np.ndarray, period_px: tuple[float, float]) -> Peak:
    """The strongest frequency of the boxes' summed power, by a centroid on a fine grid."""
    n = boxes.shape[-1]
    power = np.zeros((2 * n, n + 1))
    for i in range(0, len(boxes), 256):
        power += (np.abs(np.fft.rfft2(boxes[i:i + 256], s=(2 * n, 2 * n))) ** 2).sum(0)
    # The summed power's transform is the summed autocorrelation, which 2n samples hold whole; padded
    # with zeros it gives the same spectrum on the fine grid at the cost of one transform.
    auto = np.fft.fftshift(np.fft.irfft2(power, s=(2 * n, 2 * n)))
    pad = PAD * n
    fine = np.abs(np.fft.fftshift(np.fft.fft2(auto, s=(pad, pad))))
    ky, kx = np.indices(fine.shape) - pad // 2
    q = np.hypot(ky, kx) / pad
    band = (q > 1 / period_px[1]) & (q < 1 / period_px[0]) & (ky >= 0)
    y, x = np.unravel_index(np.argmax(np.where(band, fine, 0)), fine.shape)
    near = slice(y - 3, y + 4), slice(x - 3, x + 4)
    floor = np.median(fine[band])
    w = np.clip(fine[near] - floor, 0, None)
    return Peak(float((w * ky[near]).sum() / w.sum() / pad),
                float((w * kx[near]).sum() / w.sum() / pad), float(fine[y, x] / floor))


def fringe_period(data: np.ndarray, disc: Disc, keep: np.ndarray,
                  period_px: tuple[float, float] = (4.0, 60.0)) -> Peak:
    """The strongest fringe of the kept scan positions, to a fraction of a pixel."""
    if not keep.any():
        raise ValueError("no scan position to read fringes from")
    return _peak(_boxes(data, disc, keep), period_px)


def focus_line(nominal: list[float], periods_px: list[float]) -> tuple[float, float]:
    """Where the objective focuses this crystal, from one reflection's period at several settings.

    1/P grows in proportion to the distance from focus, so it is a line that crosses zero at focus,
    provided every setting is on the same side. Returns that setting, in the units of ``nominal``,
    and the worst relative misfit of the line (0 by construction with two settings).
    """
    inverse = 1 / np.asarray(periods_px, dtype=float)
    if inverse.size < 2 or np.ptp(nominal) == 0:
        raise ValueError("a focus line needs periods at two different settings or more")
    slope, start = np.polyfit(nominal, inverse, 1)
    misfit = np.abs(inverse - slope * np.asarray(nominal) - start).max() / inverse.mean()
    return float(-start / slope), float(misfit)


def _descan(data: np.ndarray, disc: Disc) -> np.ndarray:
    """How far the disc has moved at each scan position: a plane through its centre of mass, px."""
    ny, nx = data.shape[:2]
    yy, xx = np.indices(data.shape[2:])
    near = polar(data.shape[2:], disc.y, disc.x)[0] < 1.2 * disc.radius
    weights = np.stack([near, near * yy, near * xx]).reshape(3, -1).astype(float)
    mass = np.array([np.asarray(row, dtype=float).reshape(nx, -1) @ weights.T for row in data])
    lit = mass[..., 0] > 0
    sy, sx = np.indices((ny, nx))
    plane = np.stack([sy, sx, np.ones((ny, nx))], axis=-1)
    fit = np.linalg.lstsq(plane[lit], mass[lit][:, 1:] / mass[lit][:, :1], rcond=None)[0]
    moved = plane @ fit
    return moved - moved.mean((0, 1))


def track(data: np.ndarray, disc: Disc, keep: np.ndarray, *, step_a: float, mrad_per_px: float,
          slow_over_fast: float = 1.0, d_range_a: tuple[float, float] = (3.0, 40.0),
          period_px: tuple[float, float] = (4.0, 60.0)) -> Track:
    """Follow the strongest fringe over the kept positions and list the spacings that fit.

    ``step_a`` is the fast scan step in angstrom. The scan samples the fringes' motion once a step,
    so whole turns between steps are lost: every alias with a spacing in ``d_range_a`` is listed with
    its |defocus|. The right one is the alias that puts the fast scan axis where it is known to lie on
    the detector (from its columns towards its rows, modulo 180 deg): at ``turn_deg`` when the slow
    axis lies 90 deg after the fast one there, as it does in the scan's own picture, and at
    ``mirrored_turn_deg`` when it lies 90 deg before it.
    """
    if not keep.any():
        raise ValueError("no scan position to read fringes from")
    boxes = _boxes(data, disc, keep)
    peak = _peak(boxes, period_px)
    by, bx = np.indices(boxes.shape[1:])
    wave = np.exp(-2j * np.pi * (peak.qy * by + peak.qx * bx))
    moved = _descan(data, disc)[keep]
    c = np.tensordot(boxes, wave, 2) * np.exp(2j * np.pi * (moved @ [peak.qy, peak.qx]))
    field = np.zeros(keep.shape, complex)
    field[keep] = c / np.sqrt(np.maximum(np.abs(c), 1e-30))
    shape = PAD * keep.shape[0], PAD * keep.shape[1]
    spectrum = np.fft.fftshift(np.abs(np.fft.fft2(field, s=shape)))
    y, x = np.unravel_index(np.argmax(spectrum), shape)
    oy, ox = (np.arange(-2, 3) + v for v in (y, x))
    w = spectrum[np.ix_(oy % shape[0], ox % shape[1])] ** 2
    gy = float((w.sum(1) * (oy / shape[0] - 0.5)).sum() / w.sum())
    gx = float((w.sum(0) * (ox / shape[1] - 0.5)).sum() / w.sum())
    aliases = []
    for m in range(-3, 4):
        for n in range(-3, 4):
            g = np.array([(gy + m) / slow_over_fast, gx + n]) / step_a
            d = 1 / max(float(np.hypot(*g)), 1e-9)
            if not d_range_a[0] <= d <= d_range_a[1]:
                continue
            at = float(np.degrees(np.arctan2(*g)) % 180)
            aliases.append({
                "d_a": d, "turns": (m, n), "angle_deg": at,
                "defocus_nm": d / (peak.period_px * mrad_per_px * 1e-3) / 10,
                "turn_deg": (peak.angle_deg - at) % 180,
                "mirrored_turn_deg": (at + peak.angle_deg) % 180})
    aliases.sort(key=lambda a: a["d_a"])
    return Track(peak, int(keep.sum()), (gy, gx), float(spectrum[y, x] / np.abs(field).sum()),
                 float(spectrum[y, x] / np.median(spectrum)), aliases)
