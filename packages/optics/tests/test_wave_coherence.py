"""Partial coherence as one incoherent sum: the quadrature and what sizes it."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics.aberrations import Aberrations
from autoacem_optics.wave.coherence import (
    COHERENT,
    FWHM_PER_SIGMA,
    REACH_SIGMA,
    Spread,
    combine,
    defocus_spread,
    defocus_step_m,
    gaussian_source,
    path_smear,
    position_step_a,
    required_defocus_points,
    required_smear_points,
    required_source_points,
)
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.probe import beam_indices, probe_coefficients
from autoacem_optics.wave.scan import diffraction_series
from autoacem_optics.wave.structure import mos2_monolayer
from autoacem_optics.wave.units import wavelength_a

_HT = 80e3
_ALPHA = 0.030


def test_the_coherent_spread_is_one_sample_and_says_so() -> None:
    assert COHERENT.samples == 1
    assert COHERENT.is_coherent
    assert COHERENT.weights.tolist() == [1.0]
    assert COHERENT.offsets_a.shape == (1, 2)
    assert COHERENT.defocus_offsets_m.tolist() == [0.0]


def test_a_spread_refuses_to_exist_with_weights_that_are_not_a_quadrature() -> None:
    with pytest.raises(ValueError, match="weights must sum to 1"):
        Spread(np.zeros((2, 2)), np.zeros(2), np.array([0.5, 0.6]))
    with pytest.raises(ValueError, match="same length"):
        Spread(np.zeros((2, 2)), np.zeros(3), np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="at least one sample"):
        Spread(np.zeros((0, 2)), np.zeros(0), np.zeros(0))


def test_the_two_nyquist_steps_are_the_probe_pitch_and_the_depth_of_focus() -> None:
    """lambda/(4 alpha) is the pitch the renderer already scans at; lambda/alpha^2
    is one depth of focus, 4.6 nm here."""
    assert position_step_a(_HT, _ALPHA) == pytest.approx(wavelength_a(_HT) / (4.0 * _ALPHA))
    assert position_step_a(_HT, _ALPHA) == pytest.approx(0.3480, abs=1e-4)
    assert defocus_step_m(_HT, _ALPHA) == pytest.approx(4.640e-9, rel=1e-3)


@pytest.mark.parametrize(("fwhm_a", "expected"), [(0.5, 9), (1.0, 17), (2.0, 31), (3.0, 45)])
def test_the_source_node_count_follows_the_probe_pitch(fwhm_a: float, expected: int) -> None:
    """Measured 2026-09-05 on the 3 x 2 MoS2 fixture (80 kV / 30 mrad, C1 =
    +20 nm, grid 180 x 192, whole pattern cropped at 100 mrad): at these counts
    the deviation from 2N+1 is 4.255e-4 at worst -- 9 -> 19 gives 4.255e-4,
    17 -> 35 gives 2.486e-4, 31 -> 63 gives 5.034e-5, 45 -> 91 gives 3.843e-5,
    which is the plan's 'Measured envelope' section 3 reproduced here."""
    assert required_source_points(fwhm_a, _HT, _ALPHA) == expected
    assert expected % 2 == 1  # odd, so the coherent centre sample exists


@pytest.mark.parametrize(("sigma_nm", "expected"), [(5.0, 15), (10.0, 27), (20.0, 53)])
def test_the_defocus_node_count_follows_the_depth_of_focus(sigma_nm: float, expected: int) -> None:
    assert required_defocus_points(sigma_nm * 1e-9, _HT, _ALPHA) == expected


def test_a_gaussian_source_integrates_to_one_and_centres_on_zero() -> None:
    spread = gaussian_source(1.0, 17, ht_v=_HT, aperture_rad=_ALPHA)
    assert spread.samples == 17 * 17
    assert float(spread.weights.sum()) == pytest.approx(1.0, abs=1e-12)
    assert not spread.is_coherent
    # the first moment vanishes and the second is sigma^2 per axis
    sigma = 1.0 / FWHM_PER_SIGMA
    mean = (spread.weights[:, None] * spread.offsets_a).sum(axis=0)
    var = (spread.weights[:, None] * spread.offsets_a**2).sum(axis=0)
    assert mean == pytest.approx([0.0, 0.0], abs=1e-12)
    # +/- 3 sigma of a Gaussian holds 0.9973 of it, so the sampled variance is
    # a few percent short of sigma^2; 10 % is 3x that margin.
    assert var == pytest.approx([sigma**2, sigma**2], rel=0.10)
    assert spread.defocus_offsets_m.tolist() == [0.0] * spread.samples


def test_a_defocus_spread_is_one_dimensional_and_leaves_the_probe_where_it_is() -> None:
    spread = defocus_spread(5e-9, 15, ht_v=_HT, aperture_rad=_ALPHA)
    assert spread.samples == 15
    assert float(spread.weights.sum()) == pytest.approx(1.0, abs=1e-12)
    assert np.all(spread.offsets_a == 0.0)
    assert float(spread.defocus_offsets_m.min()) == pytest.approx(-3.0 * 5e-9)
    assert float(spread.defocus_offsets_m.max()) == pytest.approx(+3.0 * 5e-9)
    # the odd count puts a node at the centre (linspace's own midpoint)
    assert float(np.abs(spread.defocus_offsets_m).min()) == pytest.approx(0.0, abs=1e-18)


def test_a_short_quadrature_is_refused_by_name_with_the_count_it_needs() -> None:
    """Refused, never clamped: a silently coarse sum is a wrong answer with no
    warning, and a silently inflated one is a cost nobody asked for."""
    with pytest.raises(ValueError, match=r"needs at least 17 ODD .*illumination\.points"):
        gaussian_source(1.0, 9, ht_v=_HT, aperture_rad=_ALPHA)
    with pytest.raises(ValueError, match="ODD"):
        gaussian_source(1.0, 18, ht_v=_HT, aperture_rad=_ALPHA)
    with pytest.raises(ValueError, match=r"needs at least 15 ODD"):
        defocus_spread(5e-9, 7, ht_v=_HT, aperture_rad=_ALPHA)
    with pytest.raises(ValueError, match="needs at least"):
        path_smear((5.0, 0.0), 2, ht_v=_HT, aperture_rad=_ALPHA)
    # short AND even is a short count first: parity does not matter until the
    # count is big enough to have any.
    with pytest.raises(ValueError, match=r"needs at least 17 ODD .*illumination\.points"):
        gaussian_source(1.0, 8, ht_v=_HT, aperture_rad=_ALPHA)


def test_an_even_count_that_is_long_enough_is_told_to_be_odd_not_to_grow() -> None:
    """100 points is not too few, and 'raise illumination.points' would send
    that caller the wrong way; the fix is 101 or 99."""
    with pytest.raises(ValueError, match=r"must be ODD.*use 101 or 99") as excinfo:
        gaussian_source(1.0, 100, ht_v=_HT, aperture_rad=_ALPHA)
    assert "do not raise illumination.points" in str(excinfo.value)
    assert "already past the 17 needed" in str(excinfo.value)
    with pytest.raises(ValueError, match=r"must be ODD.*use 21 or 19"):
        defocus_spread(5e-9, 20, ht_v=_HT, aperture_rad=_ALPHA)


def test_a_spread_refuses_to_be_written_to_after_it_is_built() -> None:
    """COHERENT is a module singleton every caller shares, so a Spread that let
    its buffers be edited would let one caller change another's quadrature."""
    with pytest.raises(ValueError, match="read-only"):
        COHERENT.weights[0] = 99.0
    spread = gaussian_source(1.0, 17, ht_v=_HT, aperture_rad=_ALPHA)
    for array in (spread.offsets_a, spread.defocus_offsets_m, spread.weights):
        assert not array.flags.writeable
    # and the constructor copies, so the caller's own buffer is neither frozen
    # nor still wired into the Spread
    weights = np.full(2, 0.5)
    made = Spread(np.zeros((2, 2)), np.zeros(2), weights)
    weights[0] = 99.0  # the caller's array is still theirs to write
    assert made.weights.tolist() == [0.5, 0.5]


def test_a_width_that_is_negative_or_not_a_number_is_a_domain_error() -> None:
    """Zero means coherent, which is a real answer; a negative FWHM or a NaN
    sigma is a caller bug and must not be quietly rounded into it."""
    with pytest.raises(ValueError, match="source FWHM must be zero or a positive finite"):
        gaussian_source(-1.0, 17, ht_v=_HT, aperture_rad=_ALPHA)
    with pytest.raises(ValueError, match="defocus spread sigma must be zero or a positive finite"):
        defocus_spread(float("nan"), 15, ht_v=_HT, aperture_rad=_ALPHA)
    with pytest.raises(ValueError, match="defocus spread sigma must be zero or a positive finite"):
        defocus_spread(float("inf"), 15, ht_v=_HT, aperture_rad=_ALPHA)
    with pytest.raises(ValueError, match="drift path must be finite"):
        path_smear((float("inf"), 0.0), 29, ht_v=_HT, aperture_rad=_ALPHA)
    # a path is signed in each component: only its LENGTH is a width
    back = path_smear((-5.0, 0.0), 29, ht_v=_HT, aperture_rad=_ALPHA)
    assert float(back.offsets_a[0, 0]) == pytest.approx(-5.0 * 0.5 / 29)


def test_all_three_counters_return_an_odd_count() -> None:
    """One rule, not two-and-a-half: the smear counter rounds up like the other
    two, which costs at most one extra node on a top hat with no centre."""
    assert required_smear_points((5.0, 0.0), _HT, _ALPHA) == 29
    for path in [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (0.0, 4.0), (3.0, 4.0)]:
        count = required_smear_points(path, _HT, _ALPHA)
        assert count % 2 == 1
        # never more than one node past the bare Nyquist requirement
        bare = np.hypot(*path) * 2.0 / position_step_a(_HT, _ALPHA)
        assert count <= max(2, int(np.ceil(bare))) + 1
    assert required_smear_points((0.0, 0.0), _HT, _ALPHA) == 1


def test_a_zero_width_or_a_single_point_is_the_coherent_spread() -> None:
    """Every 'off' switch lands on the same object, so one identity check
    upstream ('is_coherent') answers for all of them."""
    assert gaussian_source(0.0, 99, ht_v=_HT, aperture_rad=_ALPHA) is COHERENT
    assert gaussian_source(1.0, 1, ht_v=_HT, aperture_rad=_ALPHA) is COHERENT
    assert defocus_spread(0.0, 99, ht_v=_HT, aperture_rad=_ALPHA) is COHERENT
    assert path_smear((0.0, 0.0), 99, ht_v=_HT, aperture_rad=_ALPHA) is COHERENT
    assert combine() is COHERENT
    assert combine(COHERENT, COHERENT) is COHERENT


def test_a_smear_walks_the_probe_along_the_path_with_equal_weights() -> None:
    """The exposure is not an instant: the midpoint rule over its own duration.
    5 A of drift at a 0.348 A pitch needs 5*2/0.348 = 29 steps."""
    assert required_smear_points((5.0, 0.0), _HT, _ALPHA) == 29
    spread = path_smear((5.0, 0.0), 29, ht_v=_HT, aperture_rad=_ALPHA)
    assert spread.samples == 29
    assert spread.weights == pytest.approx(np.full(29, 1.0 / 29))
    assert spread.offsets_a[:, 1] == pytest.approx(np.zeros(29))
    assert float(spread.offsets_a[0, 0]) == pytest.approx(5.0 * 0.5 / 29)
    assert float(spread.offsets_a[-1, 0]) == pytest.approx(5.0 * 28.5 / 29)


def test_combine_is_the_tensor_product_of_its_parts() -> None:
    source = gaussian_source(0.5, 9, ht_v=_HT, aperture_rad=_ALPHA)
    focus = defocus_spread(5e-9, 15, ht_v=_HT, aperture_rad=_ALPHA)
    both = combine(source, focus)
    assert both.samples == source.samples * focus.samples == 81 * 15
    assert float(both.weights.sum()) == pytest.approx(1.0, abs=1e-12)
    # every (position, defocus) pair appears exactly once, with the product weight
    assert float(both.defocus_offsets_m.max()) == pytest.approx(3.0 * 5e-9)
    assert np.unique(np.round(both.offsets_a, 12), axis=0).shape[0] == source.samples
    assert combine(source) is source


# --- fixture A: 3 x 2 MoS2, 80 kV, 30 mrad, a 244 mrad band.
# The diffraction path runs at interpolation 1 and builds no S-matrix, so the
# whole file below costs one projected potential per call and ~3.3 ms per probe
# state on a laptop.
_C1 = 20e-9
_BAND = 0.2441
_MAX_ANGLE = 0.100
#: MoS2's {100} in the orthogonal a x a*sqrt(3) cell, 1/A: |g| = 0.36541,
#: lambda*g = 15.26 mrad.
_G100 = (0.0, 2.0 / (3.160 * np.sqrt(3.0)))


@pytest.fixture(scope="module")
def fixture_a() -> tuple[object, Grid]:
    crystal = mos2_monolayer((3, 2))
    return crystal, Grid.for_structure(crystal, _HT, _BAND)


def _patterns(fixture, positions, spread, *, c1_m=_C1, chunk=32):
    """(P, h, w) float64 — the series' blocks concatenated, one row per position."""
    crystal, grid = fixture
    return np.concatenate(
        [
            np.asarray(block, dtype=np.float64)
            for block in diffraction_series(
                crystal,
                grid,
                _HT,
                _ALPHA,
                Aberrations(c1_m=c1_m),
                positions,
                _MAX_ANGLE,
                spread=spread,
                chunk=chunk,
            )
        ],
        axis=0,
    )


def _shadow_frequency(c1_m):
    """The {100} shadow-image fringe inside the disc, cycles per radian.

    A defocus magnifies the specimen into the bright-field disc, so a lattice
    vector g reads at the angular frequency ``C1 g``. It takes ``c1_m`` as an
    argument because the frequency the estimator is handed must come from the
    SAME defocus the patterns were computed at, and ``_patterns`` lets a caller
    override that.
    """
    return (c1_m * 1e10 * _G100[0], c1_m * 1e10 * _G100[1])


def _fringe_amplitude(pattern, grid, freq_xy, *, reach=0.85):
    """Peak-to-mean contrast of the in-disc fringes at ``freq_xy`` (cycles/rad).

    A raised-cosine radial window over |theta| <= reach*alpha kills the disc
    edge's own Fourier sidelobes, which otherwise swamp any real fringe by an
    order of magnitude; the windowed mean is removed, and the answer is
    2|F(f)| / <I>.
    """
    ny, nx = pattern.shape
    dy = wavelength_a(_HT) / grid.ly_a
    dx = wavelength_a(_HT) / grid.lx_a
    tx, ty = np.meshgrid(
        (np.arange(nx) - nx // 2) * dx, (np.arange(ny) - ny // 2) * dy, indexing="xy"
    )
    edge = reach * _ALPHA
    radius = np.hypot(tx, ty)
    window = np.where(radius <= edge, 0.5 * (1.0 + np.cos(np.pi * radius / edge)), 0.0)
    mean = float((window * pattern).sum() / window.sum())
    phase = np.exp(-2j * np.pi * (freq_xy[0] * tx + freq_xy[1] * ty))
    return float(2.0 * np.abs((window * (pattern - mean) * phase).sum()) / (window.sum() * mean))


def _source_at_reach(fwhm_a: float, points: int, reach: float) -> Spread:
    """``gaussian_source``'s quadrature carried out to ``reach`` sigmas instead of 3.

    The step is the one ``points`` nodes give at :data:`REACH_SIGMA`, and only
    the number of nodes changes — which is the ONLY way to see the truncation
    error, since an N -> 2N+1 ladder holds the reach fixed and cancels it. At
    ``reach == REACH_SIGMA`` this reproduces ``gaussian_source`` node for node,
    asserted below before the widened build is trusted.
    """
    sigma = fwhm_a / FWHM_PER_SIGMA
    step = 2.0 * REACH_SIGMA * sigma / (points - 1)
    half = int(np.ceil(reach * sigma / step - 1e-9))
    nodes = np.arange(-half, half + 1) * step
    weights = np.exp(-0.5 * (nodes / sigma) ** 2)
    weights = weights / weights.sum()
    gx, gy = np.meshgrid(nodes, nodes, indexing="xy")
    wx, wy = np.meshgrid(weights, weights, indexing="xy")
    return Spread(
        np.stack([gx.ravel(), gy.ravel()], axis=-1),
        np.zeros(nodes.size**2),
        (wx * wy).ravel(),
    )


def test_a_defocus_offset_is_the_same_probe_as_a_new_defocus() -> None:
    """The offset is a pure radial phase, not a second chi: prove the identity."""
    grid = Grid(nx=128, ny=128, lx_a=12.8, ly_a=12.8)
    beams = beam_indices(grid, _HT, _ALPHA)
    positions = np.array([[1.1, 2.3], [0.0, 0.0]])
    delta = 3e-9
    shifted = probe_coefficients(
        beams,
        _HT,
        Aberrations(c1_m=_C1),
        positions,
        defocus_offsets_m=np.full(2, delta),
        window_pixels=grid.pixels,
    )
    direct = probe_coefficients(
        beams, _HT, Aberrations(c1_m=_C1 + delta), positions, window_pixels=grid.pixels
    )
    # measured 4.1e-11 on a peak modulus of 4.2e-4: the complex64 floor, and
    # 1e-9 is 24x that margin.
    assert np.abs(shifted - direct).max() < 1e-9


def test_a_defocus_offset_array_of_the_wrong_length_is_refused() -> None:
    grid = Grid(nx=64, ny=64, lx_a=12.8, ly_a=12.8)
    beams = beam_indices(grid, _HT, _ALPHA)
    with pytest.raises(ValueError, match="one defocus offset per position"):
        probe_coefficients(
            beams,
            _HT,
            Aberrations(),
            np.zeros((3, 2)),
            defocus_offsets_m=np.zeros(2),
            window_pixels=grid.pixels,
        )


def test_the_coherent_spread_is_the_series_we_already_had(fixture_a) -> None:
    """The default is not 'close to' today's pattern, it is today's pattern."""
    positions = np.array([[1.1, 2.3], [0.0, 0.0]])
    default = _patterns(fixture_a, positions, COHERENT)
    crystal, grid = fixture_a
    plain = np.concatenate(
        [
            np.asarray(block, dtype=np.float64)
            for block in diffraction_series(
                crystal,
                grid,
                _HT,
                _ALPHA,
                Aberrations(c1_m=_C1),
                positions,
                _MAX_ANGLE,
                chunk=32,
            )
        ],
        axis=0,
    )
    assert np.array_equal(default, plain)
    # And it is the PROPERTY that decides, not the singleton: a hand-built
    # one-sample zero-offset Spread is coherent too, so it takes the same
    # branch and yields the same chunk-sized blocks rather than one per
    # position.
    hand = Spread(np.zeros((1, 2)), np.zeros(1), np.ones(1))
    assert hand is not COHERENT
    assert hand.is_coherent
    blocks = [
        np.asarray(block, dtype=np.float64)
        for block in diffraction_series(
            crystal,
            grid,
            _HT,
            _ALPHA,
            Aberrations(c1_m=_C1),
            positions,
            _MAX_ANGLE,
            spread=hand,
            chunk=32,
        )
    ]
    assert [len(block) for block in blocks] == [2]  # one block of two, not two of one
    assert np.array_equal(blocks[0], plain)


def test_a_spread_that_is_not_a_spread_is_refused_at_the_call(fixture_a) -> None:
    """``spread=None`` is the plausible way to write 'no spread', and COHERENT
    is what it means. An AttributeError on ``.is_coherent`` from inside the
    generator would arrive on the first block -- after the caller had committed
    memory to a 4D dataset, which is the same reason the band refusal is
    eager."""
    crystal, grid = fixture_a
    with pytest.raises(TypeError, match="pass COHERENT"):
        diffraction_series(
            crystal,
            grid,
            _HT,
            _ALPHA,
            Aberrations(),
            np.zeros((1, 2)),
            _MAX_ANGLE,
            spread=None,
        )


def test_the_sum_is_the_weighted_mean_of_its_own_samples(fixture_a) -> None:
    """Not approximately: the same three patterns, the same three weights."""
    offsets = np.array([[0.0, 0.0], [0.4, -0.2], [-0.3, 0.5]])
    weights = np.array([0.5, 0.3, 0.2])
    spread = Spread(offsets, np.zeros(3), weights)
    position = np.array([[1.1, 2.3]])
    (summed,) = _patterns(fixture_a, position, spread)
    singly = _patterns(fixture_a, position + offsets, COHERENT, chunk=1)
    manual = (singly * weights[:, None, None]).sum(axis=0)
    # the yielded block is cast back to the float32 a pattern is, so 1e-6
    # relative is the cast's own floor and not a physics tolerance
    assert summed == pytest.approx(manual, rel=1e-6, abs=1e-9)
    # Conservation has two halves, and only the second is physics. The first is
    # arithmetic -- the sum's total IS the weighted total of its samples -- and
    # 9.0e-10 measured is the float32 cast's floor, not a tolerance.
    totals = np.array([float(p.sum()) for p in singly])
    assert float(summed.sum()) == pytest.approx(float((weights * totals).sum()), rel=1e-6)
    # The second is falsifiable: the twin's cameras count electrons, so a
    # partially coherent exposure must not brighten or dim the pattern.
    # Measured 2.930e-4 here. A BOUND and not an equality because this kernel
    # is not norm-preserving -- the multislice propagator's 2/3 band mask
    # discards whatever each probe state scatters past the band, a
    # position-dependent 3e-5 to 1.9e-4 per slice, ~5e-4 by the end of the
    # stack. THAT is the cause and not the crop, because over the WHOLE grid,
    # uncropped, these three samples still total only
    # 0.999544 to 0.999740 and the sum still sits 7.3e-5 from the coherent one.
    # The 100 mrad crop widens 1.95e-4 of sample-to-sample spread to the
    # 7.64e-4 the envelope below brackets; neither loss is the sum's doing.
    assert not offsets[0].any()  # sample 0 IS the coherent probe
    assert abs(float(summed.sum()) / float(totals[0]) - 1.0) < 1e-3
    # The envelope form of the same statement, and sum(w) = 1.
    assert float(totals.min()) <= float(summed.sum()) <= float(totals.max())
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-12)


def test_a_gaussian_source_damps_the_lattice_fringes_by_exp_minus_two_pi_sq(
    fixture_a,
) -> None:
    """Why a finite source washes the lattice out of a live Ronchigram.

    A source offset s moves the probe on the cell, and the {100} lune's
    interference term carries the phase 2 pi g.s, so a Gaussian source of one
    sigma -- sigma = FWHM / (2 sqrt(2 ln 2)), the module's FWHM_PER_SIGMA --
    multiplies the fringe by exp(-2 pi^2 sigma^2 g^2), independent of C1 and of
    where in the lune it is read. Measured at C1 = +20 nm on 2026-09-06, the
    deviation from that envelope is 0.55 / 1.43 / 1.43 / 1.33 % at FWHM 0.25 /
    0.5 / 1.0 / 2.0 A -- four rows of a table that stays
    <= 1.7 % throughout.

    The 10 % bracket below is NOT 6x margin on that physics: the envelope
    carries no C1, but the ESTIMATOR does. It reads one frequency vector,
    C1 g, through a raised-cosine window over |theta| <= 0.85 alpha, and how
    faithfully it reads depends on where that frequency falls against the
    window's own width and the pattern's Nyquist, 131.1 cycles/rad here
    (dtheta_y = lambda / Ly = 3.815 mrad). At FWHM 1.0 A, where the envelope
    predicts 0.6217::

        C1 = +10 nm    36.5 cyc/rad   0.5480   -11.8 %
        C1 = +20 nm    73.1 cyc/rad   0.6306    +1.4 %   <- this test
        C1 = +25 nm    91.4 cyc/rad   0.5550   -10.7 %
        C1 = +40 nm   146.2 cyc/rad   0.5059   -18.6 %   (past Nyquist)

    So ``rel=0.10`` is the estimator's accuracy AT THIS SETTING -- C1 = +20 nm,
    the 0.85 alpha window, this fixture -- and a future C1 must both keep
    C1 |g| below the 131.1 cyc/rad Nyquist (C1 < 35.9 nm here) and be
    re-measured before the bracket is trusted at it. Cost: 0.2 + 0.6 + 2.0 s.
    """
    _crystal, grid = fixture_a
    c1_m = _C1
    freq = _shadow_frequency(c1_m)
    position = np.array([[0.0, 0.0]])
    (coherent,) = _patterns(fixture_a, position, COHERENT, c1_m=c1_m)
    reference = _fringe_amplitude(coherent, grid, freq)
    assert reference > 0.02  # measured 0.0325: there ARE fringes to damp
    g = float(np.hypot(*_G100))
    assert c1_m * 1e10 * g < grid.ly_a / (2.0 * wavelength_a(_HT))  # below Nyquist
    for fwhm_a, points in ((0.5, 9), (1.0, 17), (2.0, 31)):
        spread = gaussian_source(fwhm_a, points, ht_v=_HT, aperture_rad=_ALPHA)
        (summed,) = _patterns(fixture_a, position, spread, c1_m=c1_m)
        ratio = _fringe_amplitude(summed, grid, freq) / reference
        sigma = fwhm_a / FWHM_PER_SIGMA
        predicted = float(np.exp(-2.0 * np.pi**2 * sigma**2 * g**2))
        assert ratio == pytest.approx(predicted, rel=0.10), (
            f"FWHM {fwhm_a} A: fringe ratio {ratio:.4f} against exp(-2 pi^2 s^2 g^2) "
            f"= {predicted:.4f}"
        )
    # measured 0.9006 / 0.6306 / 0.1474 against 0.8880 / 0.6217 / 0.1494


def test_a_defocus_spread_damps_the_same_fringes(fixture_a) -> None:
    """No closed form worth asserting -- a defocus offset both shifts the fringe
    frequency and turns its phase -- so the measured table is the statement:
    0.805 at sigma = 5 nm and 0.499 at 10 nm (2026-09-05). A column's own
    number, Cc * dE/E, is of order 6 nm."""
    _crystal, grid = fixture_a
    c1_m = _C1
    freq = _shadow_frequency(c1_m)
    position = np.array([[0.0, 0.0]])
    (coherent,) = _patterns(fixture_a, position, COHERENT, c1_m=c1_m)
    reference = _fringe_amplitude(coherent, grid, freq)
    ratios = []
    for sigma_nm, points in ((5.0, 15), (10.0, 27)):
        spread = defocus_spread(sigma_nm * 1e-9, points, ht_v=_HT, aperture_rad=_ALPHA)
        (summed,) = _patterns(fixture_a, position, spread, c1_m=c1_m)
        ratios.append(_fringe_amplitude(summed, grid, freq) / reference)
    assert ratios[0] == pytest.approx(0.805, abs=0.08)  # 2x the drift a re-measure would see
    assert ratios[1] == pytest.approx(0.499, abs=0.08)
    assert ratios[1] < ratios[0] < 1.0


def test_the_quadrature_converges_at_the_count_the_rule_asks_for(fixture_a) -> None:
    """N against 2N+1, at the N ``required_source_points`` returns.

    The worst STEP row of the whole rule is FWHM 0.5 A, N = 9 -> 19: every
    wider source and the entire defocus axis converge faster. Measured through
    this kernel 2026-09-06, **4.2570e-4** of peak -- the coherence module's own
    table, which was re-taken through this same ``diffraction_series`` so the
    two agree by construction. So the 2e-3 asserted here is 4.70x the worst
    step error it can see and 1.92x the pessimistic step-plus-truncation total
    of 1.042e-3 that it cannot. This is the test that would catch a Nyquist
    rule quietly loosened.
    """
    position = np.array([[0.0, 0.0]])
    for fwhm_a in (0.5, 1.0):
        points = required_source_points(fwhm_a, _HT, _ALPHA)
        (coarse,) = _patterns(
            fixture_a, position, gaussian_source(fwhm_a, points, ht_v=_HT, aperture_rad=_ALPHA)
        )
        (fine,) = _patterns(
            fixture_a,
            position,
            gaussian_source(fwhm_a, 2 * points + 1, ht_v=_HT, aperture_rad=_ALPHA),
        )
        assert np.abs(coarse - fine).max() / coarse.max() < 2e-3


def test_the_tail_past_the_reach_is_the_floor_the_ladder_cannot_see(fixture_a) -> None:
    """The quadrature's OTHER error, and on this row the larger one.

    An N -> 2N+1 ladder holds the reach at REACH_SIGMA on every rung, so the
    tail beyond it cancels and no convergence test above can see it. Measured
    2026-09-06 at FWHM 1.0 A, reach 3 (17 nodes) against reach 5 (29 nodes) at
    an IDENTICAL step: 5.2250e-4 of peak, against that row's 2.4870e-4 step
    error (both rows of the module's re-taken table). The bracket is deliberately two-sided -- a REACH_SIGMA quietly
    lowered raises this number, and one quietly raised sinks it -- so either
    edit moves a test rather than only a docstring.
    """
    position = np.array([[0.0, 0.0]])
    near_spread = gaussian_source(1.0, 17, ht_v=_HT, aperture_rad=_ALPHA)
    wide = _source_at_reach(1.0, 17, 5.0)
    # the helper is the real builder at the real reach, so the only difference
    # between the two runs below is the tail
    same = _source_at_reach(1.0, 17, REACH_SIGMA)
    assert same.offsets_a == pytest.approx(near_spread.offsets_a)
    assert same.weights == pytest.approx(near_spread.weights)
    assert wide.samples == 29 * 29
    (near,) = _patterns(fixture_a, position, near_spread)
    (far,) = _patterns(fixture_a, position, wide)
    assert 2e-4 < np.abs(near - far).max() / near.max() < 1e-3
