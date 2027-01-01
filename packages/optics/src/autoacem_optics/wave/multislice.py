"""Multislice propagation of a batch of waves through potential slices.

One slice: multiply by the transmission ``exp(i σ V)``, then propagate the
Fresnel distance of the slice in reciprocal space with ``exp(−iπ λ Δz k²)``
under the 2/3 band mask. Plane waves in the ``exp(+2πi k·r)`` convention,
which is numpy's inverse-FFT convention, so a forward propagation is the
negative phase. Everything is batched over leading axes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .grid import Grid
from .units import interaction_parameter, wavelength_a


def _as_waves(waves: Any, grid: Grid, xp: Any) -> Any:
    """``waves`` (…, ny, nx) as complex64, or a ValueError naming both shapes."""
    psi = xp.asarray(waves, dtype=xp.complex64)
    if psi.shape[-2:] != (grid.ny, grid.nx):
        raise ValueError(f"waves are {psi.shape[-2:]}, the grid is {(grid.ny, grid.nx)}")
    return psi


def propagator(grid: Grid, ht_v: float, dz_a: float, *, xp: Any = np) -> Any:
    """The band-limited Fresnel phase over ``dz_a`` ångström at ``ht_v`` volts."""
    lam = wavelength_a(ht_v)
    k2 = grid.k2(xp)
    phase = xp.exp(-1j * np.pi * lam * float(dz_a) * k2)
    return xp.where(grid.band_mask(xp), phase, 0.0).astype(xp.complex64)


def transmission(slices: Any, ht_v: float, *, xp: Any = np) -> Any:
    """``exp(i σ V)`` of projected potential ``slices`` (S, ny, nx) in V·Å at ``ht_v`` volts."""
    sigma = interaction_parameter(ht_v)
    return xp.exp(1j * sigma * xp.asarray(slices, dtype=xp.float64)).astype(xp.complex64)


def free_space(waves: Any, grid: Grid, ht_v: float, dz_a: float, *, xp: Any = np) -> Any:
    """``waves`` (…, ny, nx) propagated ``dz_a`` ångström of vacuum at ``ht_v`` volts."""
    psi = _as_waves(waves, grid, xp)
    p = propagator(grid, ht_v, dz_a, xp=xp)
    spectrum = xp.fft.fft2(psi, axes=(-2, -1))
    return xp.fft.ifft2(spectrum * p, axes=(-2, -1)).astype(xp.complex64)


def propagate(
    waves: Any, slices: Any, grid: Grid, ht_v: float, slice_thickness_a: float, *, xp: Any = np
) -> Any:
    """Exit waves of ``waves`` (…, ny, nx) after every slice of ``slices`` (S, ny, nx).

    ``slice_thickness_a`` is the Fresnel distance of one slice, in ångström.
    """
    psi = _as_waves(waves, grid, xp)
    t = transmission(slices, ht_v, xp=xp)
    if t.ndim != 3 or t.shape[1:] != (grid.ny, grid.nx):
        raise ValueError(f"slices are {t.shape}, the grid is {(grid.ny, grid.nx)}")
    p = propagator(grid, ht_v, slice_thickness_a, xp=xp)
    for s in range(t.shape[0]):
        psi = xp.fft.ifft2(xp.fft.fft2(psi * t[s], axes=(-2, -1)) * p, axes=(-2, -1))
    return psi.astype(xp.complex64)


__all__ = ["free_space", "propagate", "propagator", "transmission"]
