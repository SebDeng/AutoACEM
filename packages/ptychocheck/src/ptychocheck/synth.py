"""A synthetic 4D-STEM set of known truth, to reconstruct at a high dose and at the real one.

If the reconstruction fails at the real dose and works at the high one, the dose is at fault; if it
works at both, look at the data or the geometry.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .arrays import Array, electron_wavelength_a, gaussian
from .recon import Recon


def make_phase(
    shape: tuple[int, int],
    dx_a: float,
    rng: np.random.Generator,
    lattice_a: float,
    lattice_rad: float = 0.15,
    film_rad: float = 0.15,
    step_rad: float = 2.0,
) -> tuple[Array, Array]:
    """(phase, amplitude): an amorphous film, a thick part behind a diagonal edge (`step_rad`, 20 %
    absorbed), and a square lattice, with its second order, over the right half."""
    yy, xx = np.indices(shape, dtype=float)
    film = gaussian(rng.standard_normal(shape), max(1.7 / dx_a, 0.5))
    phase = 0.5 + film_rad * film / film.std()
    thick = 1 / (1 + np.exp((yy / shape[0] + xx / shape[1] - 0.8) * shape[0] / np.sqrt(2) / 5))
    phase += step_rad * thick
    on = xx > 0.5 * shape[1]
    for order, size in ((1, 1.0), (2, 0.5)):
        q = 2 * np.pi * order * dx_a / lattice_a
        phase += lattice_rad * size * (np.cos(q * xx) + np.cos(q * yy)) * on
    return phase, 1 - 0.2 * thick


def make_probe(
    window_px: int, mrad_per_px: float, conv_mrad: float, kv: float, defocus_a: float
) -> Array:
    """A probe under focus by `defocus_a`, unit power, centred on pixel window/2."""
    k = (np.arange(window_px) - window_px // 2) * mrad_per_px * 1e-3  # rad
    t = np.hypot(k[:, None], k[None, :])
    aperture = np.clip((conv_mrad - t * 1e3) / mrad_per_px + 0.5, 0, 1)
    far = aperture * np.exp(1j * np.pi / electron_wavelength_a(kv) * defocus_a * t**2)
    probe = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(far)))
    return probe / np.sqrt((np.abs(probe) ** 2).sum())


def raster(scan_shape: tuple[int, int], step_px: float, offset_px: float = 4.0) -> Array:
    """The windows' top-left corners on a square raster, slow axis down."""
    return np.indices(scan_shape).reshape(2, -1).T * step_px + offset_px


def patterns(
    obj: Array, probe: Array, positions: Array, electrons: float, rng: np.random.Generator | None
) -> Iterator[Array]:
    """One pattern a position, `electrons` in each, counted (or exact without `rng`)."""
    n = probe.shape[0]
    k = np.fft.fftfreq(n)
    far = np.fft.fft2(probe)
    for y, x in positions:
        i, j = int(np.floor(y)), int(np.floor(x))
        shift = np.exp(-2j * np.pi * (k[:, None] * (y - i) + k[None, :] * (x - j)))
        wave = np.fft.fft2(np.fft.ifft2(far * shift) * obj[i : i + n, j : j + n])
        intensity = np.abs(np.fft.fftshift(wave)) ** 2
        intensity *= electrons / intensity.sum()
        yield (intensity if rng is None else rng.poisson(intensity)).astype(np.float32)


def control(
    scan_shape: tuple[int, int],
    step_a: float,
    kv: float,
    conv_mrad: float,
    mrad_per_px: float,
    defocus_a: float,
    electrons: float,
    lattice_a: float,
    window_px: int = 128,
    seed: int = 0,
) -> tuple[Recon, Iterator[Array], dict[str, float]]:
    """The truth as a `Recon`, its patterns, and the doses they stand for."""
    rng = np.random.default_rng(seed)
    dx_a = electron_wavelength_a(kv) / (window_px * mrad_per_px * 1e-3)
    if lattice_a < 4 * dx_a:
        raise ValueError(
            f"the lattice's second order needs 4 px of {dx_a:.3f} A, or a wider detector"
        )
    positions = raster(scan_shape, step_a / dx_a)
    shape = tuple((np.ceil(positions.max(axis=0)).astype(int) + window_px + 4).tolist())
    phase, amplitude = make_phase(shape, dx_a, rng, lattice_a)
    probe = make_probe(window_px, mrad_per_px, conv_mrad, kv, defocus_a)
    truth = Recon(phase, dx_a, positions, positions, scan_shape, window_px, probe[None])
    doses = {
        "electrons_per_pattern": electrons,
        "electrons_per_a2": electrons / step_a**2,
        "electrons_per_bright_field_px": electrons / (np.pi * (conv_mrad / mrad_per_px) ** 2),
    }
    frames = patterns(amplitude * np.exp(1j * phase), probe, positions, electrons, rng)
    return truth, frames, doses
