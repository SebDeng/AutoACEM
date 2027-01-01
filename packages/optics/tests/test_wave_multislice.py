"""Multislice: a gaussian spreads in free space as Fresnel says; a thin phase object phases."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics.wave import units
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.multislice import free_space, propagate, propagator, transmission


def _gaussian_wave(grid: Grid, sigma_a: float) -> np.ndarray:
    x = (np.arange(grid.nx) - grid.nx // 2) * grid.dx_a
    y = (np.arange(grid.ny) - grid.ny // 2) * grid.dy_a
    r2 = y[:, None] ** 2 + x[None, :] ** 2
    psi = np.exp(-r2 / (4.0 * sigma_a**2)).astype(np.complex64)  # |psi|^2 has sigma
    return psi / np.sqrt((np.abs(psi) ** 2).sum())


def _second_moment(psi: np.ndarray, grid: Grid) -> float:
    p = np.abs(psi) ** 2
    p /= p.sum()
    x = (np.arange(grid.nx) - grid.nx // 2) * grid.dx_a
    return float((p.sum(axis=0) * x * x).sum())


def test_propagator_is_a_pure_band_limited_phase() -> None:
    grid = Grid(nx=64, ny=48, lx_a=16.0, ly_a=12.0)
    p = propagator(grid, 80e3, 1.0)
    assert p.dtype == np.complex64 and p.shape == (48, 64)
    inside = grid.band_mask(np)
    assert np.allclose(np.abs(p[inside]), 1.0, atol=1e-6)
    assert np.all(p[~inside] == 0)
    assert p[0, 0] == pytest.approx(1.0)


def test_free_space_spreads_a_gaussian_by_the_fresnel_law() -> None:
    # |psi|^2 gaussian of sigma s spreads to sigma^2 + (lambda dz / (4 pi s))^2
    # under Fresnel propagation (Gaussian beam, paraxial).
    grid = Grid(nx=256, ny=256, lx_a=64.0, ly_a=64.0)
    sigma = 1.0
    psi = _gaussian_wave(grid, sigma)
    dz = 200.0
    lam = units.wavelength_a(80e3)
    out = free_space(psi, grid, 80e3, dz)
    predicted = sigma**2 + (lam * dz / (4.0 * np.pi * sigma)) ** 2
    assert _second_moment(out, grid) == pytest.approx(predicted, rel=0.02)
    assert float((np.abs(out) ** 2).sum()) == pytest.approx(1.0, rel=1e-5)


def test_transmission_is_exp_i_sigma_v() -> None:
    slices = np.full((2, 4, 4), 100.0, dtype=np.float32)  # V·Å
    t = transmission(slices, 80e3)
    sigma = units.interaction_parameter(80e3)
    assert t.dtype == np.complex64
    assert np.allclose(np.angle(t), sigma * 100.0, atol=1e-6)
    assert np.allclose(np.abs(t), 1.0, atol=1e-6)


def test_propagate_batches_and_a_zero_potential_is_free_space() -> None:
    grid = Grid(nx=64, ny=64, lx_a=16.0, ly_a=16.0)
    waves = np.stack([_gaussian_wave(grid, 1.0), _gaussian_wave(grid, 2.0)])
    slices = np.zeros((3, 64, 64), dtype=np.float32)
    out = propagate(waves, slices, grid, 80e3, 1.0)
    assert out.shape == waves.shape and out.dtype == np.complex64
    ref = free_space(waves, grid, 80e3, 3.0)
    assert np.allclose(out, ref, atol=1e-5)


def test_propagate_through_a_thin_phase_plate_adds_the_phase() -> None:
    grid = Grid(nx=32, ny=32, lx_a=8.0, ly_a=8.0)
    plane = np.ones((32, 32), dtype=np.complex64) / 32.0
    slices = np.full((1, 32, 32), 50.0, dtype=np.float32)
    out = propagate(plane, slices, grid, 80e3, 0.5)
    sigma = units.interaction_parameter(80e3)
    # Uniform potential: a global phase sigma*V, free-space adds nothing to a plane wave.
    assert np.allclose(np.angle(out / plane), sigma * 50.0, atol=1e-5)


def test_a_converging_wavefront_focuses_downstream_under_positive_dz() -> None:
    """Pins the propagator's sign: +dz is downstream, where a converging wave focuses."""
    grid = Grid(nx=256, ny=256, lx_a=64.0, ly_a=64.0)
    f = 400.0
    x = (np.arange(grid.nx) - grid.nx // 2) * grid.dx_a
    y = (np.arange(grid.ny) - grid.ny // 2) * grid.dy_a
    r2 = y[:, None] ** 2 + x[None, :] ** 2
    lens = np.exp(-1j * np.pi * r2 / (units.wavelength_a(80e3) * f)).astype(np.complex64)
    psi = _gaussian_wave(grid, 6.0) * lens
    assert _second_moment(free_space(psi, grid, 80e3, f), grid) < 0.5 * _second_moment(psi, grid)
    assert _second_moment(free_space(psi, grid, 80e3, -f), grid) > 2.0 * _second_moment(psi, grid)


def test_a_stack_or_a_wave_off_the_grid_is_refused_rather_than_broadcast() -> None:
    grid = Grid(nx=32, ny=32, lx_a=8.0, ly_a=8.0)
    plane = np.ones((32, 32), dtype=np.complex64) / 32.0
    off_grid = np.ones((16, 16), dtype=np.complex64)
    with pytest.raises(ValueError, match=r"slices are \(32, 32\)"):
        propagate(plane, np.zeros((32, 32), dtype=np.float32), grid, 80e3, 1.0)
    with pytest.raises(ValueError, match=r"waves are \(16, 16\)"):
        propagate(off_grid, np.zeros((1, 32, 32), dtype=np.float32), grid, 80e3, 1.0)
    with pytest.raises(ValueError, match=r"waves are \(16, 16\)"):
        free_space(off_grid, grid, 80e3, 1.0)
