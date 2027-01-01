"""A HAADF scan of MoS2 shows the lattice; a crystalline Ronchigram carries it too."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics import Aberrations
from autoacem_optics.wave.detectors import Annular, Segmented
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.scan import diffraction_series, ronchigram, scan_signal
from autoacem_optics.wave.smatrix import build_smatrix
from autoacem_optics.wave.structure import mos2_monolayer
from autoacem_optics.wave.units import wavelength_a

_HT = 80e3
_ALPHA = 0.030


@pytest.fixture(scope="module")
def smatrix():
    crystal = mos2_monolayer((3, 2))
    grid = Grid.for_structure(crystal, _HT, theta_max_rad=0.200, multiple_of=2)
    return crystal, grid, build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2)


def test_haadf_is_brightest_on_mo_dimmer_on_s_and_darkest_between(smatrix) -> None:
    crystal, _grid, sm = smatrix
    mo = crystal.positions_a[crystal.numbers == 42][0, :2]
    s = crystal.positions_a[crystal.numbers == 16][0, :2]
    between = (mo + s) / 2.0  # the Mo-S2 bond midpoint, standing on no column at all
    positions = np.array([mo, s, between])
    signal = scan_signal(sm, positions, Aberrations(), Annular(0.061, 0.200))
    assert signal.shape == (3,) and signal.dtype == np.float32
    assert signal[0] > signal[1] > signal[2] > 0.0  # Z contrast, and the gap is darkest
    assert 1e-4 < float(signal[0]) < 0.2  # a monolayer scatters a few percent into the HAADF


def test_scan_grid_shows_the_lattice_period(smatrix) -> None:
    crystal, _grid, sm = smatrix
    n = 24
    xs = np.linspace(0.0, crystal.cell_a[0], n, endpoint=False)
    ys = np.linspace(0.0, crystal.cell_a[1], n, endpoint=False)
    positions = np.array([(x, y) for y in ys for x in xs])
    image = scan_signal(sm, positions, Aberrations(), Annular(0.061, 0.200)).reshape(n, n)
    # Periodic in the cell by construction; the maxima are the 12 Mo columns of the
    # 3x2 supercell (2 per box), all symmetry-equivalent, so all 12 sit at the maximum.
    peaks = image >= np.max(image) * 0.95
    assert peaks.sum() == 12
    spectrum = np.abs(np.fft.fft2(image - image.mean()))
    # Three cells along x, but the honeycomb is invariant under (a/2, b/2), so an image
    # component (fy, fx) survives only where fx/6 + fy/4 is an integer: the x fundamental
    # is extinct at fy = 0 and appears at (2, 3), while the y-averaged profile repeats
    # every a/2 and shows up at (0, 6).
    assert spectrum[2, 3] > 0.3 * spectrum.max()  # three cells along x -> frequency 3
    assert spectrum[0, 6] > 0.3 * spectrum.max()
    assert spectrum[0, 3] < 1e-3 * spectrum.max()  # and the centring extinguishes (0, 3)


def test_segmented_signal_is_symmetric_on_a_column_and_asymmetric_beside_it(smatrix) -> None:
    crystal, _grid, sm = smatrix
    mo = crystal.positions_a[crystal.numbers == 42][0, :2]
    positions = np.array([mo, mo + np.array([0.4, 0.0])])
    seg = scan_signal(
        sm, positions, Aberrations(), Segmented(4, 0.0, _ALPHA, azimuth_rad=-np.pi / 4)
    )
    assert seg.shape == (2, 4)
    on = seg[0]
    assert abs(on[0] - on[2]) < 0.02 * on.sum()  # left/right balance on the column
    beside = seg[1]
    assert abs(beside[0] - beside[2]) > abs(on[0] - on[2])  # the beam is deflected beside it


def test_an_empty_scan_returns_an_empty_signal(smatrix) -> None:
    _crystal, _grid, sm = smatrix
    none = np.zeros((0, 2))
    assert scan_signal(sm, none, Aberrations(), Annular(0.061, 0.200)).shape == (0,)
    seg = scan_signal(sm, none, Aberrations(), Segmented(4, 0.0, _ALPHA))
    assert seg.shape == (0, 4) and seg.dtype == np.float32


def test_ronchigram_is_a_disc_with_lattice_modulation(smatrix) -> None:
    crystal, grid, _ = smatrix
    mo = crystal.positions_a[crystal.numbers == 42][0, :2]
    pattern, (pixel_y, pixel_x) = ronchigram(
        crystal, grid, _HT, _ALPHA, Aberrations(c1_m=20e-9), tuple(mo), 0.060
    )
    assert pattern.ndim == 2 and pattern.shape[0] == pattern.shape[1]
    # Square in pixels, not in angle: the cell is 15 % longer along y, so its
    # reciprocal step is 15 % smaller, and a caller that took one number for
    # both axes overstated every y angle by that ratio.
    assert pixel_x == pytest.approx(wavelength_a(_HT) / grid.lx_a, rel=1e-6)
    assert pixel_y == pytest.approx(wavelength_a(_HT) / grid.ly_a, rel=1e-6)
    assert pixel_y < pixel_x
    c = pattern.shape[0] // 2
    yy, xx = np.mgrid[0 : pattern.shape[0], 0 : pattern.shape[1]]
    r = np.hypot((yy - c) * pixel_y, (xx - c) * pixel_x)
    disc = pattern[r <= _ALPHA * 0.9]
    outside = pattern[(r > _ALPHA * 1.05) & (r <= 0.055)]
    assert disc.mean() > 20.0 * max(outside.mean(), 1e-12)  # bright disc, faint scattering beyond
    assert disc.std() / disc.mean() > 0.05  # the lattice modulates the shadow image


def test_diffraction_series_is_the_ronchigram_at_every_position(smatrix) -> None:
    crystal, grid, _ = smatrix
    positions = np.array([[1.0, 1.0], [2.5, 3.0], [4.0, 0.5]])
    blocks = list(
        diffraction_series(
            crystal, grid, _HT, _ALPHA, Aberrations(c1_m=20e-9), positions, 0.060, chunk=2
        )
    )
    assert [b.shape[0] for b in blocks] == [2, 1]  # chunked, in position order
    series = np.concatenate(blocks, axis=0)
    assert series.dtype == np.float32
    for index, position in enumerate(positions):
        one, _pixel = ronchigram(
            crystal, grid, _HT, _ALPHA, Aberrations(c1_m=20e-9), tuple(position), 0.060
        )
        assert series[index].shape == one.shape
        assert np.allclose(series[index], one, rtol=1e-4, atol=1e-9)


def test_the_chunk_size_is_only_a_batch_size(smatrix) -> None:
    crystal, grid, _ = smatrix
    positions = np.array([[1.0, 1.0], [2.5, 3.0], [4.0, 0.5], [0.2, 2.2]])
    one_at_a_time = np.concatenate(
        list(
            diffraction_series(
                crystal, grid, _HT, _ALPHA, Aberrations(), positions, 0.050, chunk=1
            )
        )
    )
    all_at_once = np.concatenate(
        list(
            diffraction_series(
                crystal, grid, _HT, _ALPHA, Aberrations(), positions, 0.050, chunk=64
            )
        )
    )
    assert np.allclose(one_at_a_time, all_at_once, rtol=1e-5, atol=1e-9)
    assert list(diffraction_series(
        crystal, grid, _HT, _ALPHA, Aberrations(), np.zeros((0, 2)), 0.050
    )) == []


def test_diffraction_series_refuses_an_angle_past_the_band(smatrix) -> None:
    crystal, grid, _ = smatrix
    with pytest.raises(ValueError, match="exceeds the grid's band"):
        list(
            diffraction_series(
                crystal, grid, _HT, _ALPHA, Aberrations(), np.array([[1.0, 1.0]]), 0.90
            )
        )
    # At the call, not on the first block: a caller sizing a 4D dataset has to be
    # refused before it commits the memory, which a lazy generator cannot do.
    with pytest.raises(ValueError, match="exceeds the grid's band"):
        diffraction_series(
            crystal, grid, _HT, _ALPHA, Aberrations(), np.array([[1.0, 1.0]]), 0.90
        )


def test_a_sequence_of_detectors_is_one_pass_and_one_stack(smatrix) -> None:
    """Seventeen segments are seventeen integrations of ONE diffraction pattern."""
    crystal, _grid, sm = smatrix
    lx, ly = crystal.cell_a
    positions = np.stack(
        np.meshgrid(
            np.linspace(0.0, lx, 6, endpoint=False),
            np.linspace(0.0, ly, 5, endpoint=False),
            indexing="xy",
        ),
        axis=-1,
    ).reshape(-1, 2)
    haadf = Annular(0.061, 0.200)
    inner = Segmented(4, 0.0, 0.010)
    outer = Segmented(4, 0.010, 0.025)
    stack = scan_signal(sm, positions, Aberrations(), [haadf, inner, outer])
    assert stack.shape == (9, len(positions)) and stack.dtype == np.float32
    # Row order follows the sequence, each segmented detector contributing
    # its sectors in order — which is what lets the renderer name the rows.
    assert np.allclose(stack[0], scan_signal(sm, positions, Aberrations(), haadf), rtol=1e-5)
    assert np.allclose(
        stack[1:5].T, scan_signal(sm, positions, Aberrations(), inner), rtol=1e-5
    )
    assert np.allclose(
        stack[5:9].T, scan_signal(sm, positions, Aberrations(), outer), rtol=1e-5
    )
    # A ring's sectors sum to the ring, so a whole detector is the sum of
    # its segments and nothing has to be scanned twice to find that out.
    whole = scan_signal(sm, positions, Aberrations(), Annular(0.0, 0.025))
    assert np.allclose(stack[1:9].sum(axis=0), whole, rtol=1e-5)
    assert scan_signal(sm, np.zeros((0, 2)), Aberrations(), [haadf, inner]).shape == (5, 0)
    with pytest.raises(ValueError, match="at least one detector"):
        scan_signal(sm, positions, Aberrations(), [])
