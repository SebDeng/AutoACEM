"""Projected potentials synthesised in reciprocal space, sliced along z."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics.wave import lobato, units
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.potential import (
    projected_potential_slices,
    single_atom_potential,
    slice_edges,
)
from autoacem_optics.wave.structure import Crystal, mos2_monolayer


def test_slice_edges_cover_the_slab_in_whole_slices() -> None:
    c = mos2_monolayer()
    edges = slice_edges(c, 1.0)
    assert edges[0] == pytest.approx(-1.59)
    assert edges[-1] >= 1.59 and len(edges) == 5  # 3.18 A of slab -> 4 slices of 1 A
    flat = Crystal(np.array([6]), np.zeros((1, 3)), (3.0, 3.0))
    assert len(slice_edges(flat, 1.0)) == 2  # a plane is one slice


def test_single_atom_potential_integrates_to_the_mott_bethe_value() -> None:
    # Integral over the cell of the projected potential = C * f_e(0) (the g = 0
    # Fourier coefficient times the area).
    grid = Grid(nx=120, ny=120, lx_a=12.0, ly_a=12.0)
    v = single_atom_potential(42, grid)
    assert v.shape == (120, 120) and v.dtype == np.float32
    total = float(v.sum()) * grid.dx_a * grid.dy_a
    f0 = float(lobato.scattering_factor(42, np.zeros(1))[0])
    assert total == pytest.approx(units.MOTT_BETHE_V_A2 * f0, rel=1e-3)
    # Peaked at the atom (the origin pixel), positive, decaying by the cell edge.
    assert np.unravel_index(int(np.argmax(v)), v.shape) == (0, 0)
    assert v[0, 60] < 0.02 * v[0, 0]


def test_heavier_atom_has_the_deeper_potential_and_mo_beats_s() -> None:
    grid = Grid(nx=80, ny=80, lx_a=8.0, ly_a=8.0)
    assert single_atom_potential(42, grid)[0, 0] > single_atom_potential(16, grid)[0, 0] > 0.0


def test_mos2_slices_put_each_atomic_plane_in_its_own_slice() -> None:
    c = mos2_monolayer((2, 2))
    grid = Grid.for_structure(c, 80e3, 0.100)
    slices = projected_potential_slices(c, grid, 1.0)
    assert slices.shape[0] == 4 and slices.shape[1:] == (grid.ny, grid.nx)
    assert slices.dtype == np.float32
    per_slice = slices.reshape(4, -1).sum(axis=1) * grid.dx_a * grid.dy_a
    f_mo = float(lobato.scattering_factor(42, np.zeros(1))[0])
    f_s = float(lobato.scattering_factor(16, np.zeros(1))[0])
    c_mb = units.MOTT_BETHE_V_A2
    # Slice 0: the lower S plane (8 atoms), slice 1: Mo (8), slice 2: empty, slice 3: upper S.
    assert per_slice[0] == pytest.approx(8 * c_mb * f_s, rel=1e-3)
    assert per_slice[1] == pytest.approx(8 * c_mb * f_mo, rel=1e-3)
    assert per_slice[2] == pytest.approx(0.0, abs=1e-6)
    assert per_slice[3] == pytest.approx(8 * c_mb * f_s, rel=1e-3)
    # Periodicity: the potential is the same at every Mo column.
    mo = c.positions_a[c.numbers == 42]
    values = [
        slices[1, round(float(y) / grid.dy_a) % grid.ny, round(float(x) / grid.dx_a) % grid.nx]
        for x, y, _ in mo
    ]
    assert np.allclose(values, values[0], rtol=1e-3)


def test_potential_is_real_and_periodic_translation_invariant() -> None:
    c = mos2_monolayer((2, 1))
    grid = Grid.for_structure(c, 80e3, 0.100)
    a = projected_potential_slices(c, grid, 1.0)
    shifted = Crystal(c.numbers, c.positions_a + np.array([grid.dx_a * 3, 0.0, 0.0]), c.cell_a)
    b = projected_potential_slices(shifted, grid, 1.0)
    assert np.allclose(np.roll(a, 3, axis=2), b, rtol=1e-4, atol=1e-4 * float(a.max()))


def test_single_atom_potential_matches_a_direct_dft_on_a_non_square_grid() -> None:
    # The reconstruction spelled out: V(r) = Σ_g V̂(g) exp(+2πi g·r) with
    # V̂(g) = (C / A) f_e(|g|) for one atom at the origin. A non-square grid and
    # an off-origin pixel pin f_e's argument (g², not |g|) and the (y, x) layout.
    grid = Grid(nx=16, ny=12, lx_a=8.0, ly_a=6.0)
    v = single_atom_potential(16, grid)
    gx = np.fft.fftfreq(grid.nx, d=grid.dx_a)
    gy = np.fft.fftfreq(grid.ny, d=grid.dy_a)
    g2 = gy[:, None] ** 2 + gx[None, :] ** 2
    v_hat = units.MOTT_BETHE_V_A2 * lobato.scattering_factor(16, g2) / (grid.lx_a * grid.ly_a)
    iy, ix = 3, 5
    phase = 2j * np.pi * (gx[None, :] * (ix * grid.dx_a) + gy[:, None] * (iy * grid.dy_a))
    expected = float(np.sum(v_hat * np.exp(phase)).real)
    assert float(v[iy, ix]) == pytest.approx(expected, rel=1e-6)
