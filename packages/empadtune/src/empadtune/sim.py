"""Synthetic scans with known aberrations, so the estimator is tested before it is believed.

A random weak-phase film under an aberrated probe, propagated to the detector frame by frame, with
Poisson noise. The film is thin and amorphous, the detector is perfect and nothing drifts: it tests
the estimator's arithmetic, not a column.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import terms
from .fit import scan_vectors
from .plan import CEOS, Calibration, Move


def synthetic_scan(
    values: dict[str, complex], *, step_m: float, rad_per_px: float, aperture_rad: float,
    shape: tuple[int, int] = (20, 20), rotation_deg: float = 0.0, slow_over_fast: float = 1.0,
    electrons: float = 54000.0, ht_v: float = 300e3, seed: int = 1, oversample: int = 4,
) -> np.ndarray:
    """A scan (slow, fast, 128, 128) of a random film by a probe with ``values`` (fit sign).

    ``electrons`` is per frame; 0 leaves the noise out.
    """
    rng = np.random.default_rng(seed)
    lam = terms.wavelength_m(ht_v)
    n = 128 * oversample
    dk = rad_per_px / oversample
    dx = lam / (n * dk)
    k = (np.arange(n) - n // 2) * dk
    ky, kx = np.meshgrid(k, k, indexing="ij")
    angles = np.column_stack([ky.ravel(), kx.ravel()])
    phase = 2 * np.pi / lam * terms.surface(angles, values).reshape(n, n)
    far = np.fft.ifftshift((np.hypot(ky, kx) <= aperture_rad) * np.exp(1j * phase))
    steps = scan_vectors(step_m, rotation_deg, slow_over_fast)
    at = np.array([steps @ (i, j) for j in range(shape[0]) for i in range(shape[1])]) / dx
    at -= at.mean(0)
    size = int(2 ** np.ceil(np.log2(2 * np.abs(at).max() + n + 8)))
    film = _film(rng, size, dx)
    f = np.fft.fftfreq(n)
    frames = np.empty((shape[0] * shape[1], 128, 128), np.float32)
    for t, place in enumerate(at):
        whole = np.floor(place).astype(int)
        part = place - whole
        ramp = np.exp(-2j * np.pi * (f[:, None] * part[0] + f[None, :] * part[1]))
        probe = np.fft.fftshift(np.fft.ifft2(far * ramp))
        y, x = size // 2 + whole - n // 2
        wave = np.fft.fftshift(np.fft.fft2(probe * film[y : y + n, x : x + n]))
        shown = (wave.real**2 + wave.imag**2).reshape(128, oversample, 128, oversample).sum((1, 3))
        shown *= (electrons or 54000.0) / shown.sum()
        frames[t] = rng.poisson(shown) if electrons else shown
    return frames.reshape(*shape, 128, 128)


def _film(rng: np.random.Generator, size: int, dx: float) -> np.ndarray:
    """A random phase of 0.3 rad rms with a carbon-like 0.25 nm texture."""
    f = np.fft.fftfreq(size, d=dx)
    smooth = np.exp(-(f[:, None] ** 2 + f[None, :] ** 2) * (np.pi * 0.25e-9) ** 2)
    phase = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * smooth).real
    return np.exp(1j * phase * 0.3 / phase.std())


@dataclass
class SimColumn:
    """A probe and a compensating corrector whose true response is not the one it is told."""

    probe: dict[str, complex]
    calibration: Calibration
    #: The true gain over the calibrated one.
    gain_error: dict[str, float] = field(default_factory=dict)
    step_m: float = 0.9e-9
    rad_per_px: float = 0.35e-3
    aperture_rad: float = 21.4e-3
    shape: tuple[int, int] = (20, 20)
    seed: int = 1
    oversample: int = 4

    def scan(self) -> np.ndarray:
        self.seed += 1
        return synthetic_scan(self.probe, step_m=self.step_m, rad_per_px=self.rad_per_px,
                              aperture_rad=self.aperture_rad, shape=self.shape,
                              seed=self.seed, oversample=self.oversample)

    def send(self, move: Move) -> None:
        """The probe's term moves by minus the true response times the value."""
        source, divisor, conjugated = CEOS[move.term]
        m = terms.parse_name(source)[1]
        cal = self.calibration
        response = np.radians(cal.response_turn_deg.get(move.term, 0.0))
        gain = cal.gain[move.term] * self.gain_error.get(move.term, 1.0)
        change = -gain * np.exp(1j * response) * move.value
        change = (np.conj(change) if conjugated else change) * divisor
        change = -change * np.exp(-1j * m * np.radians(cal.turn_deg))
        change = np.conj(change) if cal.mirrored else change
        value = self.probe.get(source, 0) + complex(change)
        self.probe[source] = complex(value.real) if m == 0 else value


def demo_column(size: int = 16, seed: int = 1) -> SimColumn:
    """A probe with 25 nm of A1, 0.2 um of B2 and 0.3 um of A2, 300 nm under focus."""

    def polar(size_m: float, deg: float, m: int) -> complex:
        return complex(size_m * np.exp(1j * m * np.radians(deg)))

    calibration = Calibration(
        turn_deg=40.0, gain={"A1": 1.0, "B2": 1.2, "A2": 1.25},
        response_turn_deg={"B2": 2.0, "A2": -4.0},
        max_step={"A1": 50e-9, "B2": 300e-9, "A2": 500e-9},
    )
    probe = {"C10": 300e-9 + 0j, "C12": polar(25e-9, 30, 2), "C21": polar(0.6e-6, -40, 1),
             "C23": polar(0.3e-6, 20, 3)}
    return SimColumn(probe, calibration, {"B2": 0.85, "A2": 1.1}, shape=(size, size), seed=seed,
                     oversample=3)
