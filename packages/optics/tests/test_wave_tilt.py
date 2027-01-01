"""A tilt that moves the disc, and the two things it must not move."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics.aberrations import Aberrations, chi, wavelength_m
from autoacem_optics.wave.coherence import gaussian_source
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.probe import beam_indices, probe_coefficients
from autoacem_optics.wave.scan import diffraction_series, ronchigram
from autoacem_optics.wave.smatrix import build_smatrix, exit_wave_direct, reduce
from autoacem_optics.wave.structure import mos2_monolayer
from autoacem_optics.wave.units import wavelength_a

_HT = 80e3
_ALPHA = 0.030
_BAND = 0.2441
_MAX_ANGLE = 0.100
_HEADROOM = 0.040


@pytest.fixture(scope="module")
def fixture_a() -> tuple[object, Grid]:
    """3 x 2 MoS2 on a 180 x 192 grid: pattern pixel 4.405 / 3.815 mrad, which
    IS the f = 1 tilt quantum."""
    crystal = mos2_monolayer((3, 2))
    return crystal, Grid.for_structure(crystal, _HT, _BAND)


def _pattern(fixture, *, c1_m, tilt_rad=(0.0, 0.0), headroom_rad=0.0, position=(1.1, 2.3)):
    crystal, grid = fixture
    (block,) = list(
        diffraction_series(
            crystal,
            grid,
            _HT,
            _ALPHA,
            Aberrations(c1_m=c1_m),
            np.array([position]),
            _MAX_ANGLE,
            tilt_rad=tilt_rad,
            headroom_rad=headroom_rad,
        )
    )
    return np.asarray(block[0], dtype=np.float64)


def _centre_of_mass_x(pattern, grid) -> float:
    nx = pattern.shape[1]
    xs = (np.arange(nx) - nx // 2) * (wavelength_a(_HT) / grid.lx_a)
    return float((pattern.sum(axis=0) * xs).sum() / pattern.sum())


def test_at_zero_headroom_a_tilt_is_the_pattern_we_have_today(fixture_a) -> None:
    """The regression this replaces, and the guarantee the default carries."""
    still = _pattern(fixture_a, c1_m=20e-9)
    leaning = _pattern(fixture_a, c1_m=20e-9, tilt_rad=(0.005, 0.0))
    reference = _pattern(fixture_a, c1_m=20e-9, tilt_rad=(0.005, 0.0), headroom_rad=0.0)
    assert np.array_equal(leaning, reference)
    _crystal, grid = fixture_a
    # Measured 2026-09-05: 5 mrad of phase-only tilt moves the centre of mass by
    # -0.067 mrad and 15 mrad by +0.078 — the disc does not move at all.
    assert abs(_centre_of_mass_x(leaning, grid) - _centre_of_mass_x(still, grid)) < 5e-4


def test_with_headroom_the_disc_moves_by_the_quantised_tilt(fixture_a) -> None:
    """The point of the whole task. Measured: a 15 mrad request quantises to
    13.214 mrad on this cell and the centre of mass moves by 13.2325 — 0.02 mrad
    out, against a 4.405 mrad pattern pixel."""
    _crystal, grid = fixture_a
    quantum = wavelength_a(_HT) / grid.lx_a
    still = _pattern(fixture_a, c1_m=0.0)
    reference = _centre_of_mass_x(still, grid)
    for requested in (quantum, 3 * quantum, 0.015):
        moved = _pattern(fixture_a, c1_m=0.0, tilt_rad=(requested, 0.0), headroom_rad=_HEADROOM)
        expected = round(requested / quantum) * quantum
        shift = _centre_of_mass_x(moved, grid) - reference
        assert shift == pytest.approx(expected, abs=quantum / 2)
        assert abs(expected - requested) <= quantum / 2 + 1e-15
    # and the requested 15 mrad landed within one quantum of 15 mrad
    assert abs(round(0.015 / quantum) * quantum - 0.015) < quantum


def test_a_tilted_pattern_at_zero_defocus_is_the_untilted_one_translated(fixture_a) -> None:
    """chi is identically zero at C1 = 0, so a quantised tilt is a pure lattice
    phase ramp on the incident probe: for a thin specimen the pattern is the
    untilted pattern rolled by tau_q / pixel. Measured correlation 0.999992 at
    one quantum and 0.999960 at three; 0.999 is comfortable margin and would
    still catch a sign error or an off-by-one in the roll."""
    _crystal, grid = fixture_a
    quantum = wavelength_a(_HT) / grid.lx_a
    still = _pattern(fixture_a, c1_m=0.0)
    for steps in (1, 3):
        moved = _pattern(
            fixture_a, c1_m=0.0, tilt_rad=(steps * quantum, 0.0), headroom_rad=_HEADROOM
        )
        rolled = np.roll(still, steps, axis=1)
        interior = (slice(20, -20), slice(20, -20))  # the roll's wrap does not count
        correlation = float(np.corrcoef(moved[interior].ravel(), rolled[interior].ravel())[0, 1])
        assert correlation > 0.999, f"{steps} quanta: correlation {correlation:.6f}"


def test_at_a_real_defocus_the_residual_is_optics_and_not_a_rounding_error(
    fixture_a,
) -> None:
    """The mirror of the test above, and NOT a test of the residual: one
    quantum divides exactly, so ``tilt_residual_rad`` is (0, 0) here. What it
    measures is that ``chi`` is not translation-invariant — at C1 = +20 nm
    moving the lit disc by a whole quantum changes WHICH aberration phase
    multiplies which beam, and the shadow image genuinely differs from the
    translated one: measured correlation 0.888 against the rolled pattern,
    where C1 = 0 gives 0.999992. If this ever rose to 0.999, the aperture would
    have stopped moving inside chi. The residual itself is pinned by the test
    below."""
    _crystal, grid = fixture_a
    quantum = wavelength_a(_HT) / grid.lx_a
    still = _pattern(fixture_a, c1_m=20e-9)
    moved = _pattern(fixture_a, c1_m=20e-9, tilt_rad=(quantum, 0.0), headroom_rad=_HEADROOM)
    interior = (slice(20, -20), slice(20, -20))
    rolled = np.roll(still, 1, axis=1)
    correlation = float(np.corrcoef(moved[interior].ravel(), rolled[interior].ravel())[0, 1])
    assert 0.5 < correlation < 0.98


def test_the_sub_quantum_residual_reaches_chi_and_the_pattern(fixture_a) -> None:
    """The residual itself, which a moved disc alone does not pin: 15 mrad on
    fixture A is 3 quanta of 4.4048 plus 1.7857 mrad that only ``chi`` can
    carry, and it must be carried ONCE.

    Both halves are asserted. The pattern differs from the exact-3-quanta one
    (measured correlation 0.9936, and a peak-normalised maximum difference of
    0.209), and the coefficients ARE
    ``exp(-i chi(lambda g + tau_r)) . lit . ramp / sqrt(W . lit)`` — built here
    from the quantum arithmetic rather than read back off the ``Beams``, so a
    kernel that dropped the residual or counted it twice cannot agree with it.
    Both mutants move these coefficients by ~1.8 of their own peak amplitude,
    which is why 1e-6 is a floor and not a tolerance (measured deviation: 0.0,
    bitwise). C1 = +20 nm on purpose: at C1 = 0 the aberration function is
    identically zero and the residual changes nothing at all (correlation
    1.000000), which is the whole reason this test is not the one above.
    """
    _crystal, grid = fixture_a
    quantum = wavelength_a(_HT) / grid.lx_a
    steps = round(0.015 / quantum)
    residual = 0.015 - steps * quantum
    assert steps == 3
    assert residual == pytest.approx(1.7857e-3, abs=1e-7)

    asked = _pattern(fixture_a, c1_m=20e-9, tilt_rad=(0.015, 0.0), headroom_rad=_HEADROOM)
    exact = _pattern(fixture_a, c1_m=20e-9, tilt_rad=(steps * quantum, 0.0), headroom_rad=_HEADROOM)
    correlation = float(np.corrcoef(asked.ravel(), exact.ravel())[0, 1])
    assert correlation < 0.999, f"correlation with the exact-3-quanta pattern {correlation:.6f}"
    assert float(np.abs(asked - exact).max() / exact.max()) > 0.05

    aberrations = Aberrations(c1_m=20e-9)
    position = (1.1, 2.3)  # the one _pattern used
    beams = beam_indices(grid, _HT, _ALPHA, 1, headroom_rad=_HEADROOM, tilt_rad=(0.015, 0.0))
    assert beams.tilt_rad == pytest.approx((steps * quantum, 0.0))
    c = probe_coefficients(beams, _HT, aberrations, np.array([position]), window_pixels=grid.pixels)
    lam = wavelength_a(_HT)
    phase = chi(
        lam * beams.gx_inv_a + residual, lam * beams.gy_inv_a, aberrations, wavelength_m(_HT)
    )
    ramp = np.exp(-2j * np.pi * (position[0] * beams.gx_inv_a + position[1] * beams.gy_inv_a))
    norm = np.sqrt(float(grid.pixels) * beams.lit_count)
    expected = (np.exp(-1j * phase) * beams.lit * ramp / norm).astype(np.complex64)
    deviation = float(np.abs(c[0] - expected).max() / np.abs(expected).max())
    assert deviation < 1e-6, (
        f"coefficients deviate from the residual's own construction {deviation:.3e}"
    )


def test_every_engine_carries_the_residual_exactly_once(fixture_a) -> None:
    """``probe_coefficients`` ADDS the residual, so any caller that also hands
    it its own ``tilt_rad`` counts it twice — and no single path can see that in
    its own output. It shows up BETWEEN paths, which is what this asserts: the
    batched series and the single-probe Ronchigram render the same tilted
    pattern (measured bitwise identical), and at f = 1 PRISM is exact, so a
    ``reduce`` of a headroomed S-matrix is the direct multislice's exit wave
    rolled onto the window (measured 1.5e-7 of the peak, against the 2e-4 the
    untilted f = 1 test allows). A residual counted twice in ``scan``, in
    ``reduce`` or in ``probe_wave`` moves one side of one of these pairs and
    not the other."""
    crystal, grid = fixture_a
    aberrations = Aberrations(c1_m=20e-9)
    position = (1.1, 2.3)
    # 3 quanta on the 3 x 2 cell (4.4048 mrad) and 2 on the 2 x 2 (6.6071):
    # the same 13.2143 mrad of motion and 1.7857 mrad of residual on both.
    tilt = (0.015, 0.0)
    (block,) = list(
        diffraction_series(
            crystal,
            grid,
            _HT,
            _ALPHA,
            aberrations,
            np.array([position]),
            _MAX_ANGLE,
            tilt_rad=tilt,
            headroom_rad=_HEADROOM,
        )
    )
    shadow, _pixel = ronchigram(
        crystal,
        grid,
        _HT,
        _ALPHA,
        aberrations,
        position,
        _MAX_ANGLE,
        tilt_rad=tilt,
        headroom_rad=_HEADROOM,
    )
    assert np.array_equal(np.asarray(block[0]), np.asarray(shadow))

    # A small cell of its own for the exact engine: 369 beams and 16 MB at
    # f = 1 with 20 mrad of headroom, 0.11 s to build.
    small = mos2_monolayer((2, 2))
    small_grid = Grid.for_structure(small, _HT, 0.120)
    smatrix = build_smatrix(
        small, small_grid, _HT, _ALPHA, interpolation=1, tilt_headroom_rad=0.020
    )
    optics = Aberrations(c1_m=2e-9, a1_m=1e-9 + 0.5e-9j)
    windows, _offsets = reduce(smatrix, np.array([position]), optics, tilt_rad=tilt)
    direct = exit_wave_direct(
        small, small_grid, _HT, _ALPHA, optics, position, tilt_rad=tilt, headroom_rad=0.020
    )
    ix = round(position[0] / small_grid.dx_a) % small_grid.nx
    iy = round(position[1] / small_grid.dy_a) % small_grid.ny
    rolled = np.roll(
        np.asarray(direct), (small_grid.ny // 2 - iy, small_grid.nx // 2 - ix), axis=(0, 1)
    )
    assert np.allclose(np.asarray(windows[0]), rolled, atol=2e-4 * float(np.abs(rolled).max()))


def test_a_spread_sums_over_the_MOVED_aperture_and_the_quantum_lands_once(
    fixture_a,
) -> None:
    """The one seam D1's two halves share, and the only place it can break.

    ``_diffraction_blocks`` closes over ONE beam set for the whole call, so
    every quadrature sample sees the same lit mask and the same residual, and
    ``probe_coefficients`` is handed no ``tilt_rad`` of its own. A future
    kernel that passed the tilt down the spread branch as well would apply the
    quantum twice — and pass every other test in this file and in
    ``test_wave_coherence.py``, because no other test puts a spread and a
    moved aperture in the same call.

    Measured 2026-09-06 on fixture A, a 0.5 A source at ``points = 9``
    (81 states) with a 15 mrad request at 40 mrad of headroom:

    * the summed pattern against the weighted sum of the same 81 tilted
      coherent patterns, **3.1e-8** of peak (asserted at 1e-6, 32x);
    * total intensity 0.99853110 against the weighted total 0.99853110,
      **2.1e-9** relative (asserted at 1e-6, 470x), inside the per-sample
      envelope 0.997914-0.998862;
    * the disc's centre of mass moves **13.177 mrad** against tau_q 13.214
      (0.037 out, asserted at half a quantum = 2.202, 59x) and nowhere near
      the 26.429 a doubled quantum would give.

    Cost: 0.4 s -- two calls of 81 patterns each through one projected
    potential, which is the whole point of the batched quadrature.
    """
    crystal, grid = fixture_a
    quantum = wavelength_a(_HT) / grid.lx_a
    aberrations = Aberrations(c1_m=20e-9)
    position = np.array([[1.1, 2.3]])
    tilt = (0.015, 0.0)
    spread = gaussian_source(0.5, 9, ht_v=_HT, aperture_rad=_ALPHA)
    assert spread.samples == 81
    assert abs(float(spread.weights.sum()) - 1.0) < 1e-12  # measured 2.2e-16

    def _series(positions, tilt_rad, **kwargs):
        blocks = diffraction_series(
            crystal,
            grid,
            _HT,
            _ALPHA,
            aberrations,
            positions,
            _MAX_ANGLE,
            tilt_rad=tilt_rad,
            headroom_rad=_HEADROOM,
            **kwargs,
        )
        return np.concatenate([np.asarray(b, dtype=np.float64) for b in blocks], axis=0)

    summed = _series(position, tilt, spread=spread)[0]
    # The same 81 states, each as its own coherent pattern at the SAME tilt:
    # one potential, 81 probe positions, then the quadrature's own weights.
    each = _series(position + spread.offsets_a, tilt)
    manual = np.tensordot(spread.weights, each, axes=(0, 0))
    assert float(np.abs(summed - manual).max()) / float(manual.max()) < 1e-6  # 3.1e-8
    assert summed.sum() == pytest.approx(manual.sum(), rel=1e-6)  # 2.1e-9
    totals = each.sum(axis=(1, 2))
    assert float(totals.min()) <= summed.sum() <= float(totals.max())

    still = _series(position, (0.0, 0.0), spread=spread)[0]
    shift = _centre_of_mass_x(summed, grid) - _centre_of_mass_x(still, grid)
    expected = round(0.015 / quantum) * quantum
    assert shift == pytest.approx(expected, abs=quantum / 2)  # 13.177 against 13.214
    assert abs(shift - 2 * expected) > quantum  # and NOT the doubled quantum


def test_a_refused_tilt_never_becomes_a_generator(fixture_a) -> None:
    """``adapters.twin_diffraction`` builds the series BEFORE it moves the clock
    or draws from the seeded stream, on the promise that ``diffraction_series``
    validates eagerly. A refusal that waited for the first ``next()`` would have
    already told the twin an exposure began."""
    crystal, grid = fixture_a
    positions = np.zeros((1, 2))

    def series(**kwargs):
        return diffraction_series(
            crystal, grid, _HT, _ALPHA, Aberrations(), positions, _MAX_ANGLE, **kwargs
        )

    with pytest.raises(ValueError, match="beam_tilt_headroom_rad"):  # past the headroom
        series(tilt_rad=(0.050, 0.0), headroom_rad=_HEADROOM)
    with pytest.raises(ValueError, match="beam_tilt_headroom_rad"):  # past the grid's band
        series(headroom_rad=0.500)
    with pytest.raises(ValueError, match="headroom_rad must be >= 0"):
        series(headroom_rad=-0.001)
    # and the request that is fine still comes back as a generator with a block
    assert next(series(tilt_rad=(0.010, 0.0), headroom_rad=_HEADROOM)).shape[0] == 1


def test_the_smatrix_path_is_bit_identical_at_zero_headroom(fixture_a) -> None:
    """One S-matrix, two reduces: today's tilt and the new code path agree to
    the last bit, which is what the golden hashes are asserting one level up."""
    crystal, grid = fixture_a
    smatrix = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2)
    assert smatrix.tilt_headroom_rad == 0.0
    assert smatrix.beams.lit is None
    positions = np.array([[0.0, 0.0], [1.1, 2.3]])
    plain, _ = reduce(smatrix, positions, Aberrations(c1_m=20e-9))
    leaning, _ = reduce(smatrix, positions, Aberrations(c1_m=20e-9), tilt_rad=(0.005, 0.0))
    assert not np.array_equal(np.asarray(plain), np.asarray(leaning))  # chi still moves
    assert smatrix.beams.at_tilt((0.005, 0.0)).tilt_rad == (0.0, 0.0)


def test_a_headroomed_smatrix_moves_the_lit_disc_and_refuses_past_it(fixture_a) -> None:
    """One STORED S-matrix serves every tilt inside its headroom, because the
    unlit beams stay in the row with a zero coefficient. Past the headroom it
    refuses by the name of the field that would fix it."""
    crystal, grid = fixture_a
    smatrix = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2, tilt_headroom_rad=0.020)
    assert smatrix.tilt_headroom_rad == 0.020
    plain = build_smatrix(crystal, grid, _HT, _ALPHA, interpolation=2)
    assert smatrix.beams.count > plain.beams.count  # measured 147 against 41, 38.8 MB
    assert smatrix.beams.at_tilt((0.0, 0.0)).lit_count == plain.beams.count
    quantum = smatrix.beams.tilt_quantum_rad[0]
    assert smatrix.beams.at_tilt((quantum, 0.0)).lit_count == plain.beams.count
    with pytest.raises(ValueError, match="beam_tilt_headroom_rad"):
        reduce(smatrix, np.zeros((1, 2)), Aberrations(), tilt_rad=(0.025, 0.0))
