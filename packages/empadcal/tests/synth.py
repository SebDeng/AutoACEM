"""Synthetic scans by wave optics, with every number known. No column, drift or detector blur."""

from __future__ import annotations

import numpy as np

from empadcal.geometry import Scan
from empadcal.numeric import wavelength_nm

SIZE = 128
HT_KV = 300.0


def film(rng: np.random.Generator, size: int, dx: float, rms_rad: float) -> np.ndarray:
    """A random phase with a 0.1 nm texture."""
    f = np.fft.fftfreq(size, d=dx)
    smooth = np.exp(-(f[:, None] ** 2 + f[None, :] ** 2) * (np.pi * 0.1) ** 2)
    phase = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * smooth).real
    return rms_rad * phase / phase.std()


def film_scan(
    scan: Scan, *, c10_nm: float, c12_nm: float = 0.0, azimuth_deg: float = 0.0,
    shape: tuple[int, int] = (32, 32), mrad_per_px: float = 0.175, alpha_mrad: float = 8.0,
    electrons: float = 0.0, seed: int = 1, rms_rad: float = 0.05,
) -> np.ndarray:
    """A scan (slow, fast, 128, 128) of a film; ``electrons`` a frame, 0 leaves the noise out."""
    rng = np.random.default_rng(seed)
    lam, theta = wavelength_nm(HT_KV), mrad_per_px * 1e-3
    dx = lam / (SIZE * theta)
    k = (np.arange(SIZE) - SIZE // 2) * theta
    y, x = np.meshgrid(k, k, indexing="ij")
    c12 = c12_nm * np.exp(2j * np.radians(azimuth_deg))
    surface = 0.5 * (c10_nm * (x**2 + y**2) + c12.real * (x**2 - y**2) + c12.imag * 2 * x * y)
    lens = (np.hypot(x, y) <= alpha_mrad * 1e-3) * np.exp(2j * np.pi / lam * surface)
    at = np.array([scan.matrix() @ (i, j) for i in range(shape[0]) for j in range(shape[1])]) / dx
    at -= at.mean(0)
    size = 2 * int(np.abs(at).max() + SIZE) + 4
    size += size % 2
    wave = np.exp(1j * film(rng, size, dx, rms_rad)).astype(np.complex64)
    f = np.fft.fftfreq(SIZE)
    far = np.fft.ifftshift(lens).astype(np.complex64)
    frames = np.empty((len(at), SIZE, SIZE), np.float32)
    for t, place in enumerate(at):
        whole = np.floor(place).astype(int)
        part = place - whole
        ramp = np.exp(-2j * np.pi * (f[:, None] * part[0] + f[None, :] * part[1]))
        probe = np.fft.fftshift(np.fft.ifft2(far * ramp.astype(np.complex64)))
        r, c = size // 2 + whole - SIZE // 2
        out = np.fft.fftshift(np.fft.fft2(probe * wave[r : r + SIZE, c : c + SIZE]))
        frames[t] = out.real**2 + out.imag**2
    frames *= (electrons or 20000.0) / frames[0].sum()
    if electrons:
        frames = rng.poisson(frames).astype(np.float32)
    return frames.reshape(*shape, SIZE, SIZE)


def disc_pattern(
    *, radius: float, centre: tuple[float, float] = (63.0, 64.5), soft_px: float = 0.6,
    spots: tuple[tuple[float, float, float], ...] = (), halo: float = 0.002, seed: int = 0,
) -> np.ndarray:
    """A mean pattern: the bright disc, weaker copies at (gy, gx, strength), and a smooth halo."""
    yy, xx = np.indices((SIZE, SIZE), dtype=float)

    def disc(cy: float, cx: float) -> np.ndarray:
        return 1 / (1 + np.exp((np.hypot(yy - cy, xx - cx) - radius) / (soft_px / 2)))

    cy, cx = centre
    out = disc(cy, cx) + halo * np.exp(-np.hypot(yy - cy, xx - cx) / 40)
    for gy, gx, strength in spots:
        out += strength * disc(cy + gy, cx + gx)
    return 1e4 * out * (1 + 0.003 * np.random.default_rng(seed).standard_normal(out.shape))


def write_empad(folder, data: np.ndarray):
    """``data`` as the EMPAD writes it, two rows without an image after each frame."""
    path = folder / f"scan_x{data.shape[1]}_y{data.shape[0]}.raw"
    full = np.zeros((*data.shape[:2], 130, SIZE), np.float32)
    full[:, :, :SIZE] = data
    full.tofile(path)
    return path
