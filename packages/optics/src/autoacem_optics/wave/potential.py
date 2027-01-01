"""Projected potential of a periodic slab, one slice at a time.

Synthesised in reciprocal space: on the reciprocal lattice of the cell the
Fourier coefficient of the projected potential is ``(C / A) Σ_j f_e(|g|)
exp(−2πi g·r_j)`` (Mott-Bethe with the Lobato scattering factor), which
makes the periodic boundary exact and costs one phase sum per element per
slice. Each atom is projected wholly into the slice its z falls in — the
"infinite projection" approximation, adequate at 1 Å slices for the flat
2-D materials the twin images.

The slices come back full-bandwidth on purpose: band-limiting the potential
here would blunt every atomic column (23-40 % off the peak across the twin's
grids, the coarser the sampling the worse) and would spoil
:func:`single_atom_potential` as a validation reference, so the 2/3 band
limit is applied downstream exactly once, in the multislice step's
propagator (``grid.band_mask``), not here. The unpaired Nyquist row and
column of an even-length grid leave a small imaginary residue (~5e-3
relative) that taking the real part symmetrises away.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .grid import Grid
from .lobato import scattering_factor
from .structure import Crystal
from .units import MOTT_BETHE_V_A2

_ATOM_CHUNK = 64


def slice_edges(crystal: Crystal, slice_thickness_a: float) -> np.ndarray:
    """Slice boundaries from z_min in steps of the thickness, covering z_max."""
    dz = float(slice_thickness_a)
    if dz <= 0.0:
        raise ValueError("slice thickness must be positive")
    z0 = crystal.z_min_a
    count = max(1, int(np.ceil((crystal.thickness_a - 1e-9) / dz)))
    return z0 + dz * np.arange(count + 1)


def _fourier_coefficients(numbers: np.ndarray, xy: np.ndarray, grid: Grid, *, xp: Any) -> Any:
    """(ny, nx) complex coefficients V̂(g) in V·Å for the given atoms."""
    kx = grid.kx(xp)
    ky = grid.ky(xp)
    g2 = grid.k2(xp)
    coefficients = xp.zeros((grid.ny, grid.nx), dtype=xp.complex128)
    for z in np.unique(numbers):
        f = scattering_factor(int(z), g2, xp=xp)
        sel = xy[numbers == z]
        phase_sum = xp.zeros((grid.ny, grid.nx), dtype=xp.complex128)
        for start in range(0, len(sel), _ATOM_CHUNK):
            chunk = xp.asarray(sel[start : start + _ATOM_CHUNK])
            # exp(-2πi (gx x + gy y)) summed over the chunk, separable in x and y.
            ex = xp.exp(-2j * np.pi * kx[None, :] * chunk[:, 0][:, None])  # (n, nx)
            ey = xp.exp(-2j * np.pi * ky[None, :] * chunk[:, 1][:, None])  # (n, ny)
            # (ey.T @ ex)[y, x] = Σ_n ey[n, y] ex[n, x]: the outer product summed
            # over the chunk, through BLAS — einsum's default path is ~50x slower.
            phase_sum = phase_sum + ey.T @ ex
        coefficients = coefficients + f * phase_sum
    return coefficients * (MOTT_BETHE_V_A2 / grid.lx_a / grid.ly_a)


def _real_space(coefficients: Any, grid: Grid, *, xp: Any) -> Any:
    return xp.real(xp.fft.ifft2(coefficients)).astype(xp.float32) * (grid.nx * grid.ny)


def single_atom_potential(z: int, grid: Grid, *, xp: Any = np) -> Any:
    """One atom of number ``z`` at the origin of the cell: (ny, nx) V·Å."""
    coefficients = _fourier_coefficients(np.array([int(z)]), np.zeros((1, 2)), grid, xp=xp)
    return _real_space(coefficients, grid, xp=xp)


def projected_potential_slices(
    crystal: Crystal, grid: Grid, slice_thickness_a: float = 1.0, *, xp: Any = np
) -> Any:
    """(S, ny, nx) float32 projected potential per slice, V·Å."""
    if abs(grid.lx_a - crystal.cell_a[0]) > 1e-9 or abs(grid.ly_a - crystal.cell_a[1]) > 1e-9:
        raise ValueError("the grid was built for a different cell than this crystal")
    edges = slice_edges(crystal, slice_thickness_a)
    count = len(edges) - 1
    out = xp.zeros((count, grid.ny, grid.nx), dtype=xp.float32)
    z = crystal.positions_a[:, 2]
    index = np.clip(np.floor((z - edges[0]) / float(slice_thickness_a)).astype(int), 0, count - 1)
    for s in range(count):
        members = index == s
        if not members.any():
            continue
        coefficients = _fourier_coefficients(
            crystal.numbers[members], crystal.positions_a[members][:, :2], grid, xp=xp
        )
        out[s] = _real_space(coefficients, grid, xp=xp)
    return out


__all__ = ["projected_potential_slices", "single_atom_potential", "slice_edges"]
