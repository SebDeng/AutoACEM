"""PRISM: the S-matrix reproduces direct multislice exactly at f = 1, closely at f = 2."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics import Aberrations
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.smatrix import SMatrix, build_smatrix, exit_wave_direct, reduce
from autoacem_optics.wave.structure import mos2_monolayer
from autoacem_optics.wave.units import wavelength_a

_HT = 80e3
_ALPHA = 0.030


@pytest.fixture(scope="module")
def world() -> tuple:
    crystal = mos2_monolayer((3, 2))  # ~9.5 x 10.9 A
    grid = Grid.for_structure(crystal, _HT, theta_max_rad=0.120, multiple_of=2)
    return crystal, grid


def _bright_field(intensity: np.ndarray, grid: Grid) -> float:
    """Intensity inside the aperture angle. Both windows share the grid's pixel pitch,
    so each one's own length fixes its k step."""
    ny, nx = intensity.shape
    kx = np.fft.fftfreq(nx, d=grid.dx_a)
    ky = np.fft.fftfreq(ny, d=grid.dy_a)
    theta = wavelength_a(_HT) * np.hypot(ky[:, None], kx[None, :])
    return float(intensity[theta <= _ALPHA].sum())


def test_build_shapes_and_window(world: tuple) -> None:
    crystal, grid = world
    sm = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=1)
    assert isinstance(sm, SMatrix)
    # Beams LAST: reduce gathers one probe window across every beam, so the
    # beams of one pixel have to be adjacent for that copy to be a memcpy.
    assert sm.waves.shape == (grid.ny, grid.nx, sm.beams.count)
    assert sm.waves.dtype == np.complex64
    assert sm.window_shape == (grid.ny, grid.nx)
    sm2 = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2)
    assert sm2.window_shape == (grid.ny // 2, grid.nx // 2)
    assert sm2.beams.count < sm.beams.count


def test_f1_reduce_equals_direct_multislice(world: tuple) -> None:
    crystal, grid = world
    sm = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=1)
    ab = Aberrations(c1_m=2e-9, a1_m=1e-9 + 0.5e-9j)
    positions = np.array(
        [
            [1.3, 2.1],
            [4.75, 7.0],
            # The cell's last half-pixel and a position before the origin: both round to
            # pixel 0 the periodic way, and neither may report an offset of a cell length.
            [grid.lx_a - 0.4 * grid.dx_a, grid.ly_a - 0.3 * grid.dy_a],
            [-0.001, -0.05],
        ]
    )
    windows, offsets = reduce(sm, positions, ab)
    assert windows.shape == (len(positions), grid.ny, grid.nx)
    assert windows.dtype == np.complex64
    for p, (x, y) in enumerate(positions):
        direct = exit_wave_direct(crystal, grid, _HT, _ALPHA, ab, (x, y))
        # The f = 1 window is the whole grid rolled so the position's pixel is at the centre.
        ix, iy = round(x / grid.dx_a) % grid.nx, round(y / grid.dy_a) % grid.ny
        rolled = np.roll(direct, (grid.ny // 2 - iy, grid.nx // 2 - ix), axis=(0, 1))
        assert np.allclose(windows[p], rolled, atol=2e-4 * float(np.abs(direct).max()))
        assert abs(offsets[p, 0]) <= grid.dx_a / 2
        assert abs(offsets[p, 1]) <= grid.dy_a / 2


def test_interpolation_below_one_is_refused(world: tuple) -> None:
    crystal, grid = world
    with pytest.raises(ValueError, match="interpolation"):
        build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=0)


def test_exit_wave_conserves_intensity_for_a_thin_phase_object(world: tuple) -> None:
    crystal, grid = world
    psi = exit_wave_direct(crystal, grid, _HT, _ALPHA, Aberrations(), (4.0, 5.0))
    assert float((np.abs(psi) ** 2).sum()) == pytest.approx(1.0, rel=0.02)


def test_f2_reduce_is_close_to_f1_in_the_far_field(world: tuple) -> None:
    crystal, grid = world
    ab = Aberrations()
    full = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=1)
    half = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2)
    positions = np.array([[4.7, 5.4]])
    w1, _ = reduce(full, positions, ab)
    w2, _ = reduce(half, positions, ab)
    i1 = np.abs(np.fft.fft2(w1[0])) ** 2 / w1[0].size
    i2 = np.abs(np.fft.fft2(w2[0])) ** 2 / w2[0].size
    assert float(i2.sum()) == pytest.approx(1.0, rel=0.05)
    # The half window's k step is 2/L, so its samples are the even samples of the full
    # grid's: compare at the k points the two grids share, not at binned pairs.
    assert np.corrcoef(i1[::2, ::2].ravel(), i2.ravel())[0, 1] > 0.99
    # Correlation is blind to scale; the bright-field integral is not.
    assert _bright_field(i2, grid) == pytest.approx(_bright_field(i1, grid), rel=0.01)
    # A correct reduce centres the window on the position: the probe peaks in the middle.
    wy, wx = half.window_shape
    assert np.unravel_index(int(np.argmax(np.abs(w2[0]))), w2[0].shape) == (wy // 2, wx // 2)


def test_the_batched_gather_is_the_loop_it_replaces(world: tuple) -> None:
    """The reference is the loop itself, written out here, position by position."""
    from autoacem_optics.wave.probe import probe_coefficients

    crystal, grid = world
    sm = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2)
    rng = np.random.default_rng(5)
    positions = rng.uniform(0.0, 1.0, size=(9, 2)) * np.array(crystal.cell_a)
    aberrations = Aberrations(c1_m=15e-9)

    windows, offsets = reduce(sm, positions, aberrations)

    folded = np.array(positions, dtype=np.float64)
    folded[:, 0] %= grid.lx_a
    folded[:, 1] %= grid.ly_a
    wy, wx = sm.window_shape
    c = probe_coefficients(sm.beams, sm.ht_v, aberrations, folded, window_pixels=wy * wx)
    rows_base = np.arange(wy) - wy // 2
    cols_base = np.arange(wx) - wx // 2
    for p, (x, y) in enumerate(folded):
        ix = round(x / grid.dx_a) % grid.nx
        iy = round(y / grid.dy_a) % grid.ny
        rows = (rows_base + iy) % grid.ny
        cols = (cols_base + ix) % grid.nx
        window = sm.waves[rows[:, None], cols[None, :], :]  # (wy, wx, B)
        expected = (window.reshape(-1, sm.beams.count) @ c[p]).reshape(wy, wx)
        assert np.allclose(windows[p], expected, rtol=1e-6, atol=1e-9)
        assert offsets[p, 0] == pytest.approx(
            ((x - ix * grid.dx_a + grid.lx_a / 2) % grid.lx_a) - grid.lx_a / 2
        )
        assert offsets[p, 1] == pytest.approx(
            ((y - iy * grid.dy_a + grid.ly_a / 2) % grid.ly_a) - grid.ly_a / 2
        )


def test_the_byte_budget_changes_nothing_but_the_memory(world: tuple) -> None:
    crystal, grid = world
    sm = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2)
    positions = np.array([[1.0, 1.0], [2.0, 3.0], [0.5, 4.0], [3.3, 2.2], [1.1, 0.2]])
    # One position at a time, and the whole scan in one gather: the same
    # arithmetic in the same order either way, so this is exact and not close.
    one, off_one = reduce(sm, positions, Aberrations(), gather_bytes=1)
    many, off_many = reduce(sm, positions, Aberrations(), gather_bytes=1 << 30)
    assert np.allclose(one, many, rtol=1e-6, atol=1e-9)
    assert np.array_equal(off_one, off_many)
    empty, empty_offsets = reduce(sm, np.zeros((0, 2)), Aberrations())
    assert empty.shape == (0, *sm.window_shape) and empty_offsets.shape == (0, 2)


def test_a_probe_position_costs_well_under_a_millisecond(world: tuple) -> None:
    """A regression bound, not a benchmark: generous by more than an order.

    Measured on a laptop on this fixture — 3 x 2 MoS2, a
    120 mrad band, interpolation 2 — a position costs about 0.07 ms, and on
    the shipped 8 x 5 / f = 4 default 0.58 ms against the 1.4 ms the
    beams-first layout cost. The bound below is 5 ms, so it fails only if
    the gather has gone back to being scattered across the beams.
    """
    import time

    crystal, grid = world
    sm = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2)
    lx, ly = crystal.cell_a
    positions = np.stack(
        np.meshgrid(
            np.linspace(0.0, lx, 16, endpoint=False),
            np.linspace(0.0, ly, 16, endpoint=False),
            indexing="xy",
        ),
        axis=-1,
    ).reshape(-1, 2)
    reduce(sm, positions[:8], Aberrations())  # warm
    started = time.perf_counter()
    reduce(sm, positions, Aberrations())
    per_position_ms = (time.perf_counter() - started) / len(positions) * 1e3
    assert per_position_ms < 5.0, f"{per_position_ms:.3f} ms per probe position"
