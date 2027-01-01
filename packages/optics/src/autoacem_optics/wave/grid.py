"""The real-space sampling grid of a periodic slab, chosen from the physics.

``dx <= lambda / (3 theta_max)``: the 2/3 anti-aliasing band limit on a
grid of pitch dx reaches the spatial frequency 1/(3 dx), and the largest
scattering angle it can represent is lambda times that. The supercell
length fixes the reciprocal step 1/L and therefore how many plane waves an
aperture holds — see :mod:`probe`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .structure import Crystal
from .units import wavelength_a

BAND_LIMIT_FRACTION = 2.0 / 3.0


def _strip_235(n: int) -> int:
    """What is left of ``n`` once every factor of 2, 3 and 5 is divided out."""
    for factor in (2, 3, 5):
        while n % factor == 0:
            n //= factor
    return n


def next_fast_length(n: int, multiple_of: int = 1) -> int:
    """The first length >= n that is a multiple of ``multiple_of`` and 2-3-5 smooth.

    ``multiple_of`` must itself be 2-3-5 smooth: any other prime factor is
    carried by every multiple, so no such length exists and the search would
    never end.
    """
    m = int(multiple_of)
    if m < 1:
        raise ValueError(f"multiple_of must be >= 1, got {multiple_of}")
    if _strip_235(m) > 1:
        raise ValueError(f"multiple_of={m} is not 2-3-5 smooth; no such length exists")
    n = max(int(n), 1)
    candidate = ((n + m - 1) // m) * m
    while _strip_235(candidate) > 1:
        candidate += m
    return candidate


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    lx_a: float
    ly_a: float

    def __post_init__(self) -> None:
        if self.nx < 4 or self.ny < 4:
            raise ValueError(f"grid needs at least 4 points per axis, got {self.nx}x{self.ny}")
        if self.lx_a <= 0.0 or self.ly_a <= 0.0:
            raise ValueError("cell lengths must be positive")

    @classmethod
    def for_structure(
        cls, crystal: Crystal, ht_v: float, theta_max_rad: float, *, multiple_of: int = 1
    ) -> Grid:
        if theta_max_rad <= 0.0:
            raise ValueError("theta_max_rad must be positive")
        limit = wavelength_a(ht_v) / (3.0 * float(theta_max_rad))
        lx, ly = crystal.cell_a
        nx = next_fast_length(int(np.ceil(lx / limit)), multiple_of)
        ny = next_fast_length(int(np.ceil(ly / limit)), multiple_of)
        return cls(nx=nx, ny=ny, lx_a=lx, ly_a=ly)

    @property
    def dx_a(self) -> float:
        return self.lx_a / self.nx

    @property
    def dy_a(self) -> float:
        return self.ly_a / self.ny

    @property
    def pixels(self) -> int:
        return self.nx * self.ny

    @property
    def kmax_inv_a(self) -> float:
        """The band limit: 2/3 of the tighter Nyquist frequency, in 1/Å."""
        return BAND_LIMIT_FRACTION * min(1.0 / (2.0 * self.dx_a), 1.0 / (2.0 * self.dy_a))

    def theta_max_rad(self, ht_v: float) -> float:
        return wavelength_a(ht_v) * self.kmax_inv_a

    def kx(self, xp: Any = np) -> Any:
        return xp.asarray(np.fft.fftfreq(self.nx, d=self.dx_a))

    def ky(self, xp: Any = np) -> Any:
        return xp.asarray(np.fft.fftfreq(self.ny, d=self.dy_a))

    def k2(self, xp: Any = np) -> Any:
        kx = self.kx(xp)
        ky = self.ky(xp)
        return ky[:, None] ** 2 + kx[None, :] ** 2

    def band_mask(self, xp: Any = np) -> Any:
        return self.k2(xp) <= self.kmax_inv_a**2


__all__ = ["BAND_LIMIT_FRACTION", "Grid", "next_fast_length"]
