"""The probe's size from measured aberrations: the one number a tune aims at.

The coherent, geometrically aberrated probe: the aperture (semi-angle alpha) times
``exp(-i 2 pi / lambda chi)``, Fourier transformed, with chi in the CEOS (Uhlemann-Haider) notation,
complex coefficients ``x + iy`` and ``w = theta_x + i theta_y``::

    chi = Re{ 1/2 w wb C1 + 1/2 wb^2 A1 + w^2 wb B2 + 1/3 wb^3 A2 + 1/4 (w wb)^2 C3 + w^3 wb S3
              + 1/4 wb^4 A3 + w^3 wb^2 B4 + w^4 wb D4 + 1/5 wb^5 A4 + 1/6 (w wb)^3 C5 + 1/6 wb^6 A5 }

D50 is the diameter of the circle about the intensity centroid that holds half the current. The
source size and the chromatic blur add in quadrature.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

#: name, power of w, power of conj(w), factor
_TERMS: tuple[tuple[str, int, int, float], ...] = (
    ("C1", 1, 1, 1 / 2),
    ("A1", 0, 2, 1 / 2),
    ("B2", 2, 1, 1.0),
    ("A2", 0, 3, 1 / 3),
    ("C3", 2, 2, 1 / 4),
    ("S3", 3, 1, 1.0),
    ("A3", 0, 4, 1 / 4),
    ("B4", 3, 2, 1.0),
    ("D4", 4, 1, 1.0),
    ("A4", 0, 5, 1 / 5),
    ("C5", 3, 3, 1 / 6),
    ("A5", 0, 6, 1 / 6),
)


def wavelength_m(kv: float) -> float:
    """The relativistic electron wavelength."""
    e, m0, c, h = 1.602176634e-19, 9.1093837015e-31, 2.99792458e8, 6.62607015e-34
    v = kv * 1e3
    return h / math.sqrt(2 * m0 * e * v * (1 + e * v / (2 * m0 * c**2)))


@dataclass(frozen=True)
class _Aperture:
    """The pixels inside the aperture, and each term's angular factor on them."""

    iy: np.ndarray
    ix: np.ndarray
    monomials: dict[str, np.ndarray]


@lru_cache(maxsize=8)
def _aperture(n: int, tmax: float, alpha: float) -> _Aperture:
    t = np.linspace(-tmax, tmax, n, endpoint=False)
    tx, ty = np.meshgrid(t, t)
    w = tx + 1j * ty
    iy, ix = np.nonzero(np.abs(w) <= alpha)
    w = w[iy, ix]
    wb = np.conj(w)
    return _Aperture(iy, ix, {name: f * w**a * wb**b for name, a, b, f in _TERMS})


@lru_cache(maxsize=8)
def _radial_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((n, n), dtype=float)
    return y, x


def _intensity(coef: Mapping[str, Sequence[float]], n: int, tmax: float, alpha: float, lam: float):
    ap = _aperture(n, tmax, alpha)
    s = np.zeros(ap.iy.shape, dtype=complex)
    for name, monomial in ap.monomials.items():
        value = coef.get(name)
        if value is None:
            continue
        v = list(value) + [0.0]
        s += monomial * complex(v[0], v[1])
    field = np.zeros((n, n), dtype=complex)
    field[ap.iy, ap.ix] = np.exp(-2j * np.pi / lam * np.real(s))
    psi = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(field)))
    return np.abs(psi) ** 2


@dataclass(frozen=True)
class ProbeModel:
    """A probe-forming setup: what turns a set of coefficients into a D50."""

    alpha_rad: float
    kv: float
    source_pm: float = 0.0
    chromatic_pm: float = 0.0
    grid: int = 512
    tmax_rad: float = 0.12

    @property
    def wavelength(self) -> float:
        return wavelength_m(self.kv)

    def coherent_d50_pm(self, coef: Mapping[str, Sequence[float]]) -> float:
        """The coherent probe's D50, without the source or the chromatic blur."""
        lam = self.wavelength
        i = _intensity(coef, self.grid, self.tmax_rad, self.alpha_rad, lam)
        i = i / i.sum()
        y, x = _radial_indices(self.grid)
        cy, cx = float((i * y).sum()), float((i * x).sum())
        r = np.hypot(y - cy, x - cx).ravel()
        order = np.argsort(r)
        cum = np.cumsum(i.ravel()[order])
        px = lam / (2 * self.tmax_rad)
        return float(2 * r[order][np.searchsorted(cum, 0.5)] * px * 1e12)

    def total_pm(self, coherent_pm: float) -> float:
        return math.sqrt(coherent_pm**2 + self.source_pm**2 + self.chromatic_pm**2)

    def d50_pm(self, coef: Mapping[str, Sequence[float]]) -> float:
        """The probe's D50 with the source and the chromatic blur."""
        return self.total_pm(self.coherent_d50_pm(coef))

    def image(
        self, coef: Mapping[str, Sequence[float]], *, n: int = 256, field_m: float = 2.4e-9
    ) -> tuple[np.ndarray, float]:
        """The coherent probe's intensity, peak 1 and rolled to the centre, and its pixel size."""
        lam = self.wavelength
        px = field_m / n
        i = _intensity(coef, n, lam / (2 * px), self.alpha_rad, lam)
        py, ix = np.unravel_index(int(np.argmax(i)), i.shape)
        i = np.roll(i, (n // 2 - int(py), n // 2 - int(ix)), axis=(0, 1))
        return i / i.max(), px


__all__ = ["ProbeModel", "wavelength_m"]
