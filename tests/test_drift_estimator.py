"""The drift estimator against exact synthetic truth, and against its own refusal.

Synthetic only, and deliberately: this file pins the arithmetic, so a failure
here is a bug in the estimator rather than a change in the twin's physics. The
twin's own envelope is ``tests/test_drift_twin.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.analysis.drift import (
    _LATTICE_CONFIRM_CONTRAST,
    _LATTICE_CONFIRM_REPEAT,
    _LATTICE_PRESENT_CONTRAST,
    ShiftEstimate,
    _repeat_contrast,
    _repeat_scores,
    _repeats_under,
    accumulate,
    estimate_shift,
    fit_drift,
    lattice_ambiguity,
    lattice_periods,
)
from autoacem.config import ESTIMATOR_WINDOW_BAR, WIDEST_WINDOW_FRACTION

#: 10 pm: the scale an atomic-resolution frame is sampled at, so every metre
#: in this file is a plausible one.
PIXEL_M = 1e-11


def _band_limited(sigma_cycles_px: float, *, seed: int = 0, size: int = 256) -> np.ndarray:
    """Aperiodic broadband speckle: white noise through a gaussian spectrum."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(size)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    spectrum = np.fft.fft2(rng.normal(size=(size, size)))
    return np.real(np.fft.ifft2(spectrum * np.exp(-k2 / (2.0 * sigma_cycles_px**2))))


def _window(field: np.ndarray, dx_px: float, dy_px: float) -> np.ndarray:
    """A 128 px window on ``field`` displaced by an exact sub-pixel amount.

    Fourier-shifted and then cropped, so content really enters at one edge and
    leaves at the other — which is what a drifting sample does under a fixed
    scan window, and what the estimator's Hann window is there for. Cropping a
    circularly shifted whole frame instead would hand the estimator a
    translation it can solve exactly and prove nothing.
    """
    ny, nx = field.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    ramp = np.exp(-2j * np.pi * (kx * dx_px + ky * dy_px))
    moved = np.real(np.fft.ifft2(np.fft.fft2(field) * ramp))
    return moved[64:192, 64:192]


def _grating(period_px: float, *, size: int = 128, axes: str = "xy") -> np.ndarray:
    rows, cols = np.mgrid[0:size, 0:size]
    out = np.zeros((size, size), dtype=np.float64)
    if "x" in axes:
        out += np.cos(2.0 * np.pi * cols / period_px)
    if "y" in axes:
        out += np.cos(2.0 * np.pi * rows / period_px)
    return out


# -- the number ---------------------------------------------------------------

TRUTHS = [
    (0.0, 0.0),
    (2.0, -3.0),
    (0.37, 1.62),
    (-4.25, 0.08),
    (0.5, 0.5),
    (1.234, -2.718),
    (-0.05, 0.13),
]


def test_a_sub_pixel_shift_is_recovered_to_the_upsample_quantum() -> None:
    """Exact truth in, the same number out — to 1/upsample of a pixel.

    Measured max error over these seven shifts: 0.0100 px, which IS one step
    of the 1/100 px refinement grid. The bound is 0.05 px, five times that.
    """
    field = _band_limited(0.25)
    reference = _window(field, 0.0, 0.0)
    for dx_px, dy_px in TRUTHS:
        estimate = estimate_shift(
            reference, _window(field, dx_px, dy_px), PIXEL_M, search_radius_m=8 * PIXEL_M
        )
        assert estimate.dx_m / PIXEL_M == pytest.approx(dx_px, abs=0.05)
        assert estimate.dy_m / PIXEL_M == pytest.approx(dy_px, abs=0.05)


def test_the_result_is_si_and_says_what_it_could_be_wrong_by() -> None:
    field = _band_limited(0.25)
    estimate = estimate_shift(
        _window(field, 0.0, 0.0),
        _window(field, 2.0, -3.0),
        PIXEL_M,
        search_radius_m=8 * PIXEL_M,
    )
    assert isinstance(estimate, ShiftEstimate)
    # The pair is (dx, dy) in that order and in metres — a property that
    # returned (dy, dx), or pixels, passes every other assertion in this file.
    assert estimate.shift_m[0] == pytest.approx(2.0 * PIXEL_M, abs=0.05 * PIXEL_M)
    assert estimate.shift_m[1] == pytest.approx(-3.0 * PIXEL_M, abs=0.05 * PIXEL_M)
    assert estimate.search_radius_m == pytest.approx(8 * PIXEL_M)
    assert estimate.ambiguity_m == ()  # nothing periodic: nothing to alias by
    assert estimate.confidence > 2.0  # measured 223 on this pair


def test_a_coarser_upsample_lands_on_coarser_ground() -> None:
    """``upsample`` is the refinement grid, and it is honest about being one."""
    field = _band_limited(0.25)
    estimate = estimate_shift(
        _window(field, 0.0, 0.0),
        _window(field, 2.37, -3.62),
        PIXEL_M,
        search_radius_m=8 * PIXEL_M,
        upsample=1,
    )
    assert estimate.dx_m / PIXEL_M == pytest.approx(round(2.37), abs=1e-9)
    assert estimate.dy_m / PIXEL_M == pytest.approx(round(-3.62), abs=1e-9)


# -- the ambiguity ------------------------------------------------------------


def test_lattice_periods_finds_nothing_where_there_is_nothing() -> None:
    """An estimator that calls speckle a crystal refuses honest work."""
    assert lattice_periods(_window(_band_limited(0.25), 0.0, 0.0), PIXEL_M) == ()
    assert lattice_periods(np.random.default_rng(3).normal(size=(128, 128)), PIXEL_M) == ()
    assert lattice_periods(np.full((64, 64), 7.0), PIXEL_M) == ()


def test_lattice_periods_reads_a_square_lattice_and_a_single_grating() -> None:
    """Measured: a 10 px square lattice reads 10.011 px, 0.11 % high."""
    square = lattice_periods(_grating(10.0), PIXEL_M)
    assert len(square) == 2
    for period in square:
        assert float(np.hypot(*period)) / PIXEL_M == pytest.approx(10.0, rel=0.02)
    # Two DIFFERENT translations, not the same one twice: a caller asking
    # "is my error a lattice vector" needs both basis vectors.
    dot = square[0][0] * square[1][0] + square[0][1] * square[1][1]
    assert abs(dot) < 0.1 * (PIXEL_M * 10.0) ** 2

    # One direction only: the dual basis is not defined, and the honest answer
    # is that one plane spacing.
    single = lattice_periods(_grating(10.0, axes="x"), PIXEL_M)
    assert len(single) == 1
    assert float(np.hypot(*single[0])) / PIXEL_M == pytest.approx(10.0, rel=0.02)
    # ``orders`` truncates to the SHORTEST translations rather than returning
    # a different set: one order of the square lattice is its 10 px x-vector,
    # not the 14.2 px diagonal and not both axes.
    one_order = lattice_periods(_grating(10.0), PIXEL_M, orders=1)
    assert len(one_order) == 1
    assert float(np.hypot(*one_order[0])) / PIXEL_M == pytest.approx(10.0, rel=0.02)
    assert abs(one_order[0][1]) / PIXEL_M < 0.1  # the x-vector, unrotated


# -- the refusal --------------------------------------------------------------


def test_a_window_wider_than_half_the_lattice_is_refused_not_clamped() -> None:
    """The whole point: a silent clamp returns a confident lattice constant."""
    lattice = _grating(10.0)
    with pytest.raises(ValueError, match="modulo the lattice"):
        estimate_shift(lattice, lattice, PIXEL_M, search_radius_m=6 * PIXEL_M)
    with pytest.raises(ValueError, match="modulo the lattice"):
        estimate_shift(lattice, lattice, PIXEL_M)  # no window at all is the widest window

    inside = estimate_shift(lattice, lattice, PIXEL_M, search_radius_m=4 * PIXEL_M)
    assert inside.dx_m == pytest.approx(0.0, abs=1e-15)
    assert inside.dy_m == pytest.approx(0.0, abs=1e-15)


def test_the_bar_this_estimator_refuses_at_is_the_one_the_config_ties_itself_to() -> None:
    """Two spellings of half a lattice constant, pinned against each other.

    ``config.ESTIMATOR_WINDOW_BAR`` restates this refusal so
    ``check_drift_windows`` can tie a site's ``alias_fraction`` to a window
    the estimator will actually admit — ``config`` sits under ``analysis`` in
    the layering and cannot import it. Two copies of one number is how the
    two came apart in the first place, so the copy is pinned here: the
    estimator refuses AT the bar and admits one part in a thousand under it,
    on a lattice whose translation this test knows exactly.
    """
    lattice = _grating(10.0)
    shortest = min(float(np.hypot(*period)) for period in lattice_periods(lattice, PIXEL_M))
    with pytest.raises(ValueError, match="modulo the lattice"):
        estimate_shift(lattice, lattice, PIXEL_M, search_radius_m=ESTIMATOR_WINDOW_BAR * shortest)
    admitted = estimate_shift(
        lattice, lattice, PIXEL_M, search_radius_m=0.999 * ESTIMATOR_WINDOW_BAR * shortest
    )
    assert admitted.search_radius_m == pytest.approx(0.999 * ESTIMATOR_WINDOW_BAR * shortest)
    # And the widest window the config table can name is inside that bar.
    assert WIDEST_WINDOW_FRACTION < ESTIMATOR_WINDOW_BAR


def test_a_declared_band_coarser_than_the_lattice_lifts_the_refusal() -> None:
    """Suppress the comb and the wide window is admissible again."""
    lattice = _grating(10.0)
    wide = estimate_shift(
        lattice, lattice, PIXEL_M, search_radius_m=6 * PIXEL_M, keep_periods_m=(20 * PIXEL_M, None)
    )
    assert wide.dx_m == pytest.approx(0.0, abs=1e-15)
    # A band FINER than the lattice suppresses nothing that matters, and the
    # refusal stands.
    with pytest.raises(ValueError, match="modulo the lattice"):
        estimate_shift(
            lattice,
            lattice,
            PIXEL_M,
            search_radius_m=6 * PIXEL_M,
            keep_periods_m=(5 * PIXEL_M, None),
        )


def test_the_same_band_applied_to_the_frames_lifts_nothing() -> None:
    """A real positive radial weight cannot change what a frame repeats under.

    This is why the band belongs on the normalised cross-power spectrum. The
    twin measures the other half of the finding (DESIGN §3.17): applied to the
    frames, the same 6.3 A gaussian returns an answer a whole lattice constant
    out where ``keep_periods_m`` returns 0.25 px of bias.
    """
    lattice = _grating(10.0)
    ky = np.fft.fftfreq(128, d=PIXEL_M)[:, None]
    kx = np.fft.fftfreq(128, d=PIXEL_M)[None, :]
    kc = 1.0 / (20 * PIXEL_M)
    weight = np.exp(-(ky**2 + kx**2) / (2.0 * kc * kc))
    filtered = np.real(np.fft.ifft2(np.fft.fft2(lattice) * weight))
    assert lattice_periods(filtered, PIXEL_M) != ()
    with pytest.raises(ValueError, match="modulo the lattice"):
        estimate_shift(filtered, filtered, PIXEL_M, search_radius_m=6 * PIXEL_M)


# -- refusals that are about the caller ---------------------------------------


def test_malformed_input_is_refused_by_name() -> None:
    good = _window(_band_limited(0.25), 0.0, 0.0)
    with pytest.raises(ValueError, match="differ in shape"):
        estimate_shift(good, good[:64], PIXEL_M)
    with pytest.raises(ValueError, match="2-D"):
        estimate_shift(np.zeros(16), np.zeros(16), PIXEL_M)
    with pytest.raises(ValueError, match="pixel size"):
        estimate_shift(good, good, 0.0)


def test_frames_with_nothing_in_them_are_refused_rather_than_answered() -> None:
    """A flat correlation's argmax is a corner, and a corner is half a frame.

    Before this refusal the estimator answered a blanked-detector pair with
    (-65, -65) px and ``confidence = inf`` — the most confident possible way
    to be wrong. There is no shift to measure between two frames with no
    common structure, and saying so is the only honest answer.
    """
    blank = np.zeros((128, 128))
    flat = np.full((128, 128), 7.0)
    for reference, moved in ((blank, blank), (flat, flat), (blank, flat)):
        with pytest.raises(ValueError, match="no peak"):
            estimate_shift(reference, moved, PIXEL_M, search_radius_m=8 * PIXEL_M)


# -- the refusal has to be earned, not declared -------------------------------


def _blurred(frame: np.ndarray, psf_px: float = 2.0) -> np.ndarray:
    """A frame through a gaussian PSF: a probe with a real, finite size."""
    ny, nx = frame.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    return np.real(
        np.fft.ifft2(np.fft.fft2(frame) * np.exp(-2.0 * (np.pi * psf_px) ** 2 * (ky**2 + kx**2)))
    )


def _poisson(frame: np.ndarray, counts_per_px: float, seed: int) -> np.ndarray:
    """``frame`` rescaled to a mean dose and sampled: the 10 us dwell's shot noise."""
    positive = frame - frame.min()
    return (
        np.random.default_rng(seed)
        .poisson(positive / positive.mean() * counts_per_px)
        .astype(np.float64)
    )


def _lattice_with_landmarks(
    amplitude: float = 0.25, *, seed: int = 5, size: int = 256
) -> np.ndarray:
    """A 10 px lattice plus weak aperiodic structure coarse enough to survive a low-pass.

    The landmarks are what a declared band is supposed to leave behind to
    register on. They are a quarter of the lattice's amplitude, so the frame
    is still unambiguously a crystal and ``lattice_periods`` still reads it.
    """
    rows, cols = np.mgrid[0:size, 0:size]
    lattice = np.cos(2.0 * np.pi * cols / 10.0) + np.cos(2.0 * np.pi * rows / 10.0)
    landmarks = _band_limited(0.03, seed=seed, size=size)
    return lattice + amplitude * landmarks / landmarks.std()


def test_the_lift_is_earned_by_suppression_not_by_declaring_a_coarser_number() -> None:
    """A low-pass at the lattice constant still passes 0.61 of it, and aliases.

    Measured on this fixture, true shift a + 0.6 px in a 15 px window: the
    1.00x band lifted the refusal and returned +0.58 px -- one lattice
    constant out -- at a confidence of 1.12, which is the alias wearing the
    answer's clothes. The gate is the weight the band actually leaves at the
    first lattice order (0.2), not the period the caller wrote down.
    """
    field = _lattice_with_landmarks()
    reference = _window(field, 0.0, 0.0)
    moved = _window(field, 10.6, 0.0)  # one lattice constant plus 0.6 px
    shortest = min(float(np.hypot(*period)) for period in lattice_periods(reference, PIXEL_M))

    # Coarser than the lattice, and still no suppression: refused.
    for multiple in (1.00, 1.02):
        with pytest.raises(ValueError, match="does not suppress the comb"):
            estimate_shift(
                reference,
                moved,
                PIXEL_M,
                search_radius_m=15 * PIXEL_M,
                keep_periods_m=(multiple * shortest, None),
            )

    # Genuine suppression: the wide window is admissible and the landmarks
    # carry the true shift. Measured errors -0.45 px (2x) and -0.50 px (3x)
    # against the 0.7 px bound.
    for multiple in (2.0, 3.0):
        estimate = estimate_shift(
            reference,
            moved,
            PIXEL_M,
            search_radius_m=15 * PIXEL_M,
            keep_periods_m=(multiple * shortest, None),
        )
        assert estimate.dx_m / PIXEL_M == pytest.approx(10.6, abs=0.7)


def test_the_refusal_message_names_the_band_it_would_take() -> None:
    """A refusal a caller cannot act on is a dead end, not a diagnostic."""
    field = _lattice_with_landmarks()
    reference = _window(field, 0.0, 0.0)
    shortest = min(float(np.hypot(*period)) for period in lattice_periods(reference, PIXEL_M))
    with pytest.raises(ValueError) as excinfo:
        estimate_shift(
            reference,
            reference,
            PIXEL_M,
            search_radius_m=15 * PIXEL_M,
            keep_periods_m=(shortest, None),
        )
    message = str(excinfo.value)
    assert "passes 0.607 of the first lattice order" in message
    # 1.79 x the lattice is where the weight reaches 0.2.
    assert f"{shortest * 1.7941225779941015 * 1e12:.1f} pm" in message


# -- a lattice the frame does not have ----------------------------------------


def test_aperiodic_content_is_not_called_a_crystal_at_any_dose() -> None:
    """Speckle has no lattice, and a fictional one refuses valid work.

    A reported lattice is not cosmetic: it is what ``estimate_shift`` refuses
    a wide window on, and what it hands the caller in ``ambiguity_m``. This
    file's seeds 0-19; the forty beyond them are the next test.
    """
    for seed in range(8):
        aperiodic = _window(_band_limited(0.06, seed=seed), 0.0, 0.0)
        assert lattice_periods(aperiodic, PIXEL_M) == ()
        assert lattice_periods(_blurred(aperiodic), PIXEL_M) == ()

    # And the estimate on such a pair answers, with nothing to alias by.
    field = _blurred(_window(_band_limited(0.06, seed=1), 0.0, 0.0))
    moved = _blurred(_window(_band_limited(0.06, seed=1), 1.5, -0.5))
    estimate = estimate_shift(field, moved, PIXEL_M, search_radius_m=8 * PIXEL_M)
    assert estimate.ambiguity_m == ()

    # Shot noise at the 10 us dwell is where the false lattices used to live.
    # Measured 0/20 once the frame itself has to confirm the translation.
    found = sum(
        lattice_periods(
            _poisson(_window(_band_limited(0.06, seed=seed), 0.0, 0.0), 8.0, 500 + seed), PIXEL_M
        )
        != ()
        for seed in range(20)
    )
    assert found == 0

    # The rules that reject those must still accept a real comb: measured
    # 10.011 px here, and 10.11-10.14 px on the twin's MoS2 at 8 counts/px.
    assert lattice_periods(_grating(10.0), PIXEL_M) != ()


# -- the declared window is a bound -------------------------------------------


def test_the_answer_never_leaves_the_declared_search_window() -> None:
    """``search_radius_m`` is a guarantee, so the refinement respects it too.

    The +/-1 px refinement grid straddles the masked argmax and so reaches
    outside the window: before it was masked as well, 18 of 40 answers landed
    beyond a declared 5.00 px radius, the worst at 5.97 px. Truths past the
    radius are answered wrongly -- that is what a window means -- but they
    are answered inside it.
    """
    field = _band_limited(0.25)
    reference = _window(field, 0.0, 0.0)
    radius_px = 5.0
    for truth_px in (4.5, 5.0, 5.5, 6.0, 6.5, 7.0):
        estimate = estimate_shift(
            reference, _window(field, truth_px, 0.0), PIXEL_M, search_radius_m=radius_px * PIXEL_M
        )
        magnitude = float(np.hypot(*estimate.shift_m)) / PIXEL_M
        assert magnitude <= radius_px * (1.0 + 1e-9)
    # And inside the window the answer is still the truth.
    inside = estimate_shift(
        reference, _window(field, 4.5, 0.0), PIXEL_M, search_radius_m=5 * PIXEL_M
    )
    assert inside.dx_m / PIXEL_M == pytest.approx(4.5, abs=0.05)


# -- proposals are not evidence -----------------------------------------------


def _hex_lattice(a_px: float, *, size: int = 128) -> np.ndarray:
    """A hexagonal lattice of constant ``a_px``: three fringe families at 60 degrees."""
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float64)
    spacing = a_px * np.sqrt(3.0) / 2.0
    out = np.zeros((size, size), dtype=np.float64)
    for angle in (0.0, np.pi / 3.0, 2.0 * np.pi / 3.0):
        out += np.cos(2.0 * np.pi * (cols * np.cos(angle) + rows * np.sin(angle)) / spacing)
    return out


def _superlattice(size: int = 128) -> np.ndarray:
    """Columns every 10 px, alternating in height: the true x period is 20 px.

    The brightest FFT peak is the 10 px one, so the spectral search proposes a
    translation the frame does NOT repeat under -- the same shape of mistake
    the twin makes at C1 = 0, where its brightest pair yields 5.83 A vectors
    and the frame repeats under 10.11 A.
    """
    rows, cols = np.mgrid[0:size, 0:size]
    return (
        np.cos(2.0 * np.pi * cols / 10.0)
        + np.cos(2.0 * np.pi * cols / 20.0)
        + np.cos(2.0 * np.pi * rows / 10.0)
    )


def _harmonic_grating(
    period_px: float = 10.0, *, weight: float = 1.2, size: int = 128
) -> np.ndarray:
    """A grating whose SECOND harmonic outweighs its fundamental.

    So the brightest thing in its FFT sits at 2/period, and the translation
    the spectral search proposes is half the period the picture actually has
    -- which is also exactly where the fundamental anti-correlates.
    """
    _rows, cols = np.mgrid[0:size, 0:size]
    return np.cos(2.0 * np.pi * cols / period_px) + weight * np.cos(4.0 * np.pi * cols / period_px)


def _grey_lattice(noise: float = 1.2) -> np.ndarray:
    """A 10 px square lattice under enough aperiodic content to bury it.

    The frame still repeats under its axis vectors — it is a lattice, and the
    speckle on top of it does not move — but not by enough to confirm: the
    contrast falls into the grey band while the diagonals, which anti-correlate
    twice over at their half-shift, still clear the bar.

    Deterministic (seed 7) and near a cliff, which is worth knowing before
    this fixture is reused: 2 confirmed / 4 present holds from 1.15 to 1.27
    and steps to 2/3 at 1.28 and 1/2 at 1.30. The default sits 6 % below the
    first step, so it is a pin on one point of a staircase, not a plateau.
    """
    speckle = _window(_band_limited(0.06, seed=7), 0.0, 0.0)
    return _grating(10.0) + noise * speckle / speckle.std()


def test_a_high_correlation_alone_is_not_a_lattice_and_the_half_shift_is_why() -> None:
    """The reason the confirmation is a contrast: smooth frames correlate with everything.

    Measured here: a smooth aperiodic field correlates +0.9707 with its own
    2 px shift, all but level with a real 10 px grating against its own
    lattice vector (+0.9731) -- and the two are 0.002 apart, so no threshold
    on r separates them at all. Against half the shift they separate
    completely: the grating scores +0.960 on the contrast, the speckle -0.017.

    The three bars below are lower bounds on a correlation, which cannot
    exceed 1.0, so the 2x margin rule cannot apply to them and the
    measurement is quoted instead: 0.9707 and 0.9731 against 0.95, and 0.9598
    against 0.9. What carries this test is not their margin but the CONTRAST
    pair beside them, where the separation is 0.98 wide.
    """
    smooth = _window(_band_limited(0.015, seed=2), 0.0, 0.0)
    assert _repeats_under(smooth, 2.0, 0.0) > 0.95  # measured 0.9707
    assert _repeat_contrast(smooth, 2.0, 0.0) < 0.05  # measured -0.0172
    assert lattice_periods(smooth, PIXEL_M) == ()

    grating = _grating(10.0)
    assert _repeats_under(grating, 10.0, 0.0) > 0.95  # measured 0.9731
    assert _repeat_contrast(grating, 10.0, 0.0) > 0.9  # measured 0.9598
    # ...and the frame does not repeat under half of it, nor under a stranger.
    assert _repeat_contrast(grating, 5.0, 0.0) < 0.0
    assert _repeat_contrast(grating, 3.7, 0.0) < 0.0


def test_no_aperiodic_frame_in_forty_seeds_reports_a_lattice_at_any_dose() -> None:
    """One hundred and twenty draws, no crystal in any of them.

    Spectral thresholds were tuned to pass twenty seeds and failed on the next
    forty -- 2/40 noiseless, 1/40 blurred, 2/40 Poisson. The frame's own
    answer does not need tuning: the largest contrast any of these 120 draws
    produces is -0.013, against a bar of 0.5.
    """
    worst = -np.inf
    for seed in range(20, 60):
        aperiodic = _window(_band_limited(0.06, seed=seed), 0.0, 0.0)
        for frame in (aperiodic, _blurred(aperiodic), _poisson(aperiodic, 8.0, 500 + seed)):
            assert lattice_periods(frame, PIXEL_M) == ()
            # And nothing lands in the grey band either, which is what makes
            # that band affordable: it costs no aperiodic frame its window.
            assert lattice_ambiguity(frame, PIXEL_M) == ()
            worst = max(worst, _repeat_contrast(frame, 15.5, 0.0))
    # And not marginally: the bar could be halved and still reject all 120.
    assert worst < 0.5 * _LATTICE_CONFIRM_CONTRAST
    # The grey floor has the same room: -0.013 against a floor of 0.10, and
    # 1500 further draws top out at -0.074.
    assert worst < _LATTICE_PRESENT_CONTRAST


def test_the_lattices_are_confirmed_and_still_read_their_own_constant() -> None:
    """Rejecting everything is easy; the bar has to leave the real ones standing."""
    square = lattice_periods(_grating(10.0), PIXEL_M)
    assert len(square) == 2
    for period in square:
        assert float(np.hypot(*period)) / PIXEL_M == pytest.approx(10.0, rel=0.02)

    hexagonal = lattice_periods(_hex_lattice(10.11), PIXEL_M)
    assert len(hexagonal) == 2
    for period in hexagonal:
        assert float(np.hypot(*period)) / PIXEL_M == pytest.approx(10.11, rel=0.02)

    # Every one of them clears the shipped 0.5 bar with room: measured 0.9594
    # (both square vectors) and 1.1763 / 1.2141 (hexagonal), and 1.03 to 1.16
    # on the twin's MoS2 at C1 = 0, +5 and +10 nm. The bar asserted here is an
    # ABSOLUTE 0.9, not a multiple of `_LATTICE_CONFIRM_CONTRAST`: a bar
    # derived from the constant it is meant to police moves with it, and
    # halving the constant left this test green. What polices the constant
    # itself is `test_a_proposal_the_frame_does_not_repeat_under_is_dropped`,
    # whose superlattice translation scores 0.39 and must stay unconfirmed.
    for frame, periods in ((_grating(10.0), square), (_hex_lattice(10.11), hexagonal)):
        for period in periods:
            contrast = _repeat_contrast(frame, period[0] / PIXEL_M, period[1] / PIXEL_M)
            assert contrast > 0.9


def test_a_proposal_the_frame_does_not_repeat_under_is_dropped() -> None:
    """The brightest peak can name a translation the picture does not have.

    Measured on this fixture: the 10 px x-translation the FFT proposes scores
    a contrast of 0.39 -- the columns alternate in height, so the frame really
    repeats at 20 px -- and it is dropped. What comes back are translations
    that do confirm.
    """
    frame = _superlattice()
    assert _repeat_contrast(frame, 10.0, 0.0) < _LATTICE_CONFIRM_CONTRAST

    periods = lattice_periods(frame, PIXEL_M)
    assert periods != ()
    for period in periods:
        # No pure-x 10 px translation among them, and everything returned
        # is something the frame was measured to repeat under.
        assert not (abs(period[0] / PIXEL_M - 10.0) < 0.5 and abs(period[1] / PIXEL_M) < 0.5)
        assert (
            _repeat_contrast(frame, period[0] / PIXEL_M, period[1] / PIXEL_M)
            >= _LATTICE_CONFIRM_CONTRAST
        )


def test_a_contrast_bought_from_the_half_shift_alone_does_not_confirm() -> None:
    """The contrast is a DIFFERENCE, and a difference can be bought outright.

    Half a period is where a fundamental anti-correlates hardest, so a
    candidate sitting there collects a contrast from the half-shift term
    without the frame repeating under it at all. Measured on this fixture:
    the 5.00 px translation its brightest peak proposes scores a contrast of
    +0.735 -- admitted, on that rule alone -- against a correlation of only
    +0.158, while the 10 px period the picture really has scores +0.895.
    With the floor the frame confirms nothing, and the honest reading of that
    is the one :func:`lattice_periods` documents: the only candidate this
    frame's FFT offers is one it does not repeat under, so there is no
    translation to report and no alias to warn about. Without the floor it
    would report 5.00 px and cap a caller's window at 2.5 px in the name of a
    lattice the picture does not have.
    """
    frame = _harmonic_grating()
    proposed, proposed_contrast = _repeat_scores(frame, 5.0, 0.0)
    assert proposed_contrast > _LATTICE_CONFIRM_CONTRAST  # +0.735, admitted on contrast
    assert proposed < _LATTICE_CONFIRM_REPEAT  # +0.158, and the frame does not repeat

    real, real_contrast = _repeat_scores(frame, 10.0, 0.0)
    assert real > _LATTICE_CONFIRM_REPEAT  # +0.895
    assert real_contrast > _LATTICE_CONFIRM_CONTRAST  # +0.737

    assert lattice_periods(frame, PIXEL_M) == ()
    # Not even grey: the r floor has it before the contrast band is reached.
    assert lattice_ambiguity(frame, PIXEL_M) == ()


def test_a_lattice_only_maybe_there_narrows_the_window_without_being_reported() -> None:
    """The grey band: unconfirmed, but a window still has to answer to it.

    Measured on this fixture — a 10 px lattice under 1.2 sigma of speckle.
    The axis vectors score r = 0.385 and 0.427 at contrasts of 0.137 and
    0.225: over the 0.10 floor, under the 0.5 bar, so `lattice_periods` does
    not report them and `lattice_ambiguity` does. The diagonals confirm at
    0.693, and confirmation alone would therefore have allowed a window out
    to 7.07 px — through translations of 10.01 px that the frame really does
    have. The grey band is what stops that at 5.00 px.
    """
    frame = _grey_lattice()
    confirmed = lattice_periods(frame, PIXEL_M)
    assert len(confirmed) == 2
    for period in confirmed:
        assert float(np.hypot(*period)) / PIXEL_M == pytest.approx(14.15, rel=0.02)

    present = lattice_ambiguity(frame, PIXEL_M)
    assert len(present) == 4  # the two grey axes, then the two confirmed diagonals
    assert present[:2] != confirmed[:2]
    for period in present[:2]:
        assert float(np.hypot(*period)) / PIXEL_M == pytest.approx(10.02, rel=0.02)
        repeat, contrast = _repeat_scores(frame, period[0] / PIXEL_M, period[1] / PIXEL_M)
        assert repeat > _LATTICE_CONFIRM_REPEAT
        assert _LATTICE_PRESENT_CONTRAST <= contrast < _LATTICE_CONFIRM_CONTRAST

    # 6 px is inside half the confirmed 14.15 px and outside half the grey
    # 10.01 px, so it is exactly the window the band exists to refuse.
    with pytest.raises(ValueError, match="modulo the lattice"):
        estimate_shift(frame, frame, PIXEL_M, search_radius_m=6.0 * PIXEL_M)
    inside = estimate_shift(frame, frame, PIXEL_M, search_radius_m=4.9 * PIXEL_M)
    assert inside.dx_m == pytest.approx(0.0, abs=1e-15)
    assert inside.ambiguity_m == present
    # And it says the ambiguity it reports is not a measurement.
    assert inside.lattice_confirmed is False
    plain = estimate_shift(_grating(10.0), _grating(10.0), PIXEL_M, search_radius_m=4.0 * PIXEL_M)
    assert plain.lattice_confirmed is True


# -- the series ---------------------------------------------------------------


def _estimates(pairs: list[tuple[float, float]], *, confidence: float = 5.0) -> list[ShiftEstimate]:
    return [
        ShiftEstimate(dx_m=dx, dy_m=dy, confidence=confidence, ambiguity_m=(), search_radius_m=None)
        for dx, dy in pairs
    ]


def test_accumulate_turns_pairwise_shifts_into_displacements_from_the_first_frame() -> None:
    """A periodic field caps the window at half a lattice constant, so a series
    is registered pair by pair and summed. The chain is as trustworthy as its
    weakest link, so the worst confidence travels with it."""
    chain = accumulate(
        [
            ShiftEstimate(1e-11, 2e-11, 9.0, (), 1e-10),
            ShiftEstimate(1e-11, -1e-11, 3.0, (), 1e-10),
            ShiftEstimate(2e-11, 0.0, 7.0, (), 1e-10),
        ]
    )
    assert [e.dx_m for e in chain] == pytest.approx([1e-11, 2e-11, 4e-11])
    assert [e.dy_m for e in chain] == pytest.approx([2e-11, 1e-11, 1e-11])
    assert [e.confidence for e in chain] == [9.0, 3.0, 3.0]
    assert accumulate([]) == ()

    # The window belonged to one pair and bounds nothing about their sum, so
    # the chain drops it; the lattice it could be wrong by travels.
    lattice = ((3.16e-10, 0.0),)
    walked = accumulate([ShiftEstimate(1e-11, 0.0, 4.0, lattice, 1e-10, True)])
    assert walked[0].search_radius_m is None
    assert walked[0].ambiguity_m == lattice
    assert walked[0].lattice_confirmed is True


def test_fit_drift_recovers_an_exact_line_exactly() -> None:
    times = [0.0, 1.0, 2.0, 3.0, 4.0]
    fit = fit_drift(
        _estimates([(100e-12 * t, -50e-12 * t) for t in times]), times, dose_e_per_nm2=3.07e7
    )
    assert fit.vx_m_per_s == pytest.approx(100e-12, rel=1e-9)
    assert fit.vy_m_per_s == pytest.approx(-50e-12, rel=1e-9)
    assert fit.vx_sigma_m_per_s == pytest.approx(0.0, abs=1e-24)
    assert fit.residual_m == pytest.approx(0.0, abs=1e-24)
    assert (fit.frames, fit.span_s) == (5, 4.0)
    assert fit.settle_amplitude_m is None and fit.settle_time_s is None
    assert fit.dose_e_per_nm2 == pytest.approx(3.07e7)


def test_the_sigma_is_the_standard_error_of_the_slope() -> None:
    """Scatter the points and the reported sigma has to grow with it."""
    rng = np.random.default_rng(0)
    times = list(np.linspace(0.0, 8.0, 17))
    quiet = fit_drift(_estimates([(100e-12 * t, 0.0) for t in times]), times)
    noisy = fit_drift(
        _estimates([(100e-12 * t + rng.normal(0.0, 2e-11), 0.0) for t in times]), times
    )
    assert quiet.vx_sigma_m_per_s < noisy.vx_sigma_m_per_s
    # 20 pm of scatter over an 8 s span of 17 points: sigma ~ s / sqrt(sum dt^2)
    # ~ 2e-11 / 9.8 ~ 2 pm/s. The bound is 10 pm/s, five times that.
    assert noisy.vx_sigma_m_per_s < 1e-11
    assert abs(noisy.vx_m_per_s - 100e-12) < 3.0 * noisy.vx_sigma_m_per_s


def test_the_sigma_is_nominal_once_the_error_model_is_declared_and_wrong_otherwise() -> None:
    """``errors`` is the one thing the numbers cannot say for themselves.

    :func:`accumulate` sums pairwise shifts, so an error made once is carried
    to the end of the series: the displacements are a random walk and a
    straight least-squares fit assumes they are not. Measured over 400 draws
    of a fifteen-pair series with 12 pm of per-pair scatter, all four
    combinations, and the fit is only calibrated on the diagonal:

    ======================  ========  ==========  ==========
    series                  errors=   coverage    mean sigma
    ======================  ========  ==========  ==========
    accumulated chain       (default) 0.145       1.25 pm/s
    accumulated chain       accum.    0.670       5.52 pm/s
    independent points      (default) 0.705       1.25 pm/s
    independent points      accum.    1.000       8.14 pm/s
    ======================  ========  ==========  ==========

    The RMS error of the accumulated chain is 5.6 pm/s either way, so 5.52 is
    the honest bar and 1.25 is four times too small. Declared the other way
    round it is four times too large. Nominal 1 sigma coverage is 0.683.
    """
    rng = np.random.default_rng(1)
    dt, pairs, scatter, truth = 0.5638, 15, 1.2e-11, 100e-12
    times = [dt * i for i in range(1, pairs + 1)]
    scored: dict[str, list[float]] = {"walk": [], "declared": [], "direct": [], "over": []}
    for _ in range(400):
        chain = accumulate(
            _estimates([(truth * dt + rng.normal(0, scatter), 0.0) for _ in range(pairs)])
        )
        points = _estimates([(truth * t + rng.normal(0, scatter), 0.0) for t in times])
        for key, series, kwargs in (
            ("walk", chain, {}),
            ("declared", chain, {"errors": "accumulated"}),
            ("direct", points, {}),
            ("over", points, {"errors": "accumulated"}),
        ):
            fit = fit_drift(series, times, **kwargs)
            scored[key].append(abs(fit.vx_m_per_s - truth) / fit.vx_sigma_m_per_s)

    covered = {key: float(np.mean(np.array(z) <= 1.0)) for key, z in scored.items()}
    # The two calibrated cases, both against the nominal 0.683.
    assert 0.55 < covered["declared"] < 0.80  # measured 0.670
    assert 0.55 < covered["direct"] < 0.80  # measured 0.705
    # And the two that are told the wrong thing, in the two directions.
    assert covered["walk"] < 0.35  # measured 0.145: a sigma four times too small
    assert covered["over"] > 0.95  # measured 1.000: and here four times too large


def test_the_accumulated_arm_does_not_care_what_the_clock_was_zeroed_at() -> None:
    """Only differences of the times enter it, and that is load-bearing.

    The first cut of this arm put a virtual ``(t = 0, s = 0)`` point in front
    of the series to buy one more interval, which is right exactly when t = 0
    is the reference frame's own time and silently wrong otherwise: the same
    chain against instrument timestamps starting at +5 s fitted +21.9 pm/s
    and at +100 s fitted +0.61 pm/s, for a truth of +100, with only the
    residual to hint at it. Differencing the given points alone costs that
    one interval and cannot be wrong about the origin.
    """
    rng = np.random.default_rng(0)
    dt, pairs, scatter = 0.5638, 15, 1.2e-11
    chain = accumulate(
        _estimates([(100e-12 * dt + rng.normal(0, scatter), 0.0) for _ in range(pairs)])
    )
    base = [dt * i for i in range(1, pairs + 1)]
    reference = fit_drift(chain, base, errors="accumulated")
    for offset in (5.0, 100.0):
        shifted = fit_drift(chain, [t + offset for t in base], errors="accumulated")
        assert shifted.vx_m_per_s == pytest.approx(reference.vx_m_per_s, rel=1e-9)
        assert shifted.vx_sigma_m_per_s == pytest.approx(reference.vx_sigma_m_per_s, rel=1e-9)
        assert shifted.residual_m == pytest.approx(reference.residual_m, rel=1e-9)
        settled = fit_drift(
            chain, [t + offset for t in base], model="velocity+settle", errors="accumulated"
        )
        assert settled.vx_m_per_s == pytest.approx(
            fit_drift(chain, base, model="velocity+settle", errors="accumulated").vx_m_per_s,
            rel=1e-9,
        )


def test_the_residual_is_what_says_a_pair_slipped() -> None:
    """The velocity and its sigma stay self-consistent through a slip.

    One lattice constant dropped into the middle of a fifteen-pair series
    moves the fitted velocity from +93.5 to +130.9 pm/s against a truth of
    +100 — and the sigma moves with it, 4.95 to 36.2 pm/s, so the fit sits
    1.3 sigma from the truth before and 0.9 after. Neither number can be read
    as an alarm. The residual can: 13.4 pm to 76.9 pm, a factor of 5.8, and
    the bound below is 3.
    """
    rng = np.random.default_rng(0)
    dt, pairs, scatter = 0.5638, 15, 1.2e-11
    times = [dt * i for i in range(1, pairs + 1)]
    clean_pairs = [
        (100e-12 * dt + rng.normal(0, scatter), -50e-12 * dt + rng.normal(0, scatter))
        for _ in range(pairs)
    ]
    slipped_pairs = list(clean_pairs)
    slipped_pairs[7] = (slipped_pairs[7][0] + 3.16e-10, slipped_pairs[7][1])

    clean = fit_drift(accumulate(_estimates(clean_pairs)), times, errors="accumulated")
    slipped = fit_drift(accumulate(_estimates(slipped_pairs)), times, errors="accumulated")

    assert slipped.residual_m > 3.0 * clean.residual_m  # measured 5.78x
    # A two-sided PIN rather than a bound, and on a deterministic series
    # (seed 0, no instrument): measured 13.751 pm, which is the 12 pm scatter
    # this series was built with and not "a few". The finding is carried by
    # the ratio above, which has 1.9x of room; this line is what says the
    # residual reads the scatter it was given.
    assert 1.3e-11 < clean.residual_m < 1.7e-11
    # The velocity moved by a third of itself and the fit did not notice.
    assert abs(slipped.vx_m_per_s - clean.vx_m_per_s) > 3e-11
    assert abs(slipped.vx_m_per_s - 100e-12) < 1.5 * slipped.vx_sigma_m_per_s


def test_the_settle_model_recovers_an_exponential_the_line_alone_cannot() -> None:
    """DESIGN §3.14 models a post-move settle as one exponential, so that is
    what is fitted — no state-space tracker."""
    times = list(np.linspace(0.0, 6.0, 25))
    amplitude, tau = 5e-10, 1.5
    shifts = [(100e-12 * t + amplitude * np.exp(-t / tau), -50e-12 * t) for t in times]
    settled = fit_drift(_estimates(shifts), times, model="velocity+settle")
    line = fit_drift(_estimates(shifts), times, model="velocity")
    assert settled.settle_time_s == pytest.approx(tau, rel=0.25)
    assert settled.settle_amplitude_m == pytest.approx(amplitude, rel=0.25)
    # The straight line is dragged by the decaying head; the settle model is not.
    assert abs(settled.vx_m_per_s - 100e-12) < abs(line.vx_m_per_s - 100e-12)
    assert settled.residual_m < 0.1 * line.residual_m


def test_fit_drift_refuses_what_it_cannot_fit() -> None:
    times = [0.0, 1.0, 2.0]
    with pytest.raises(ValueError, match="at least three points"):
        fit_drift(_estimates([(0.0, 0.0), (1e-11, 0.0)]), times[:2])
    with pytest.raises(ValueError, match="shifts for"):
        fit_drift(_estimates([(0.0, 0.0), (1e-11, 0.0)]), times)
    with pytest.raises(ValueError, match="at least four points"):
        fit_drift(
            _estimates([(0.0, 0.0), (1e-11, 0.0), (2e-11, 0.0)]), times, model="velocity+settle"
        )
    with pytest.raises(ValueError, match="unknown drift model"):
        fit_drift(_estimates([(0.0, 0.0), (1e-11, 0.0), (2e-11, 0.0)]), times, model="kalman")
    with pytest.raises(ValueError, match="unknown error model"):
        fit_drift(_estimates([(0.0, 0.0), (1e-11, 0.0), (2e-11, 0.0)]), times, errors="correlated")


def test_fit_drift_refuses_a_time_base_that_cannot_carry_a_velocity() -> None:
    """A velocity is metres PER SECOND, and least squares will invent both.

    Four frames stamped with one time fitted vx = 60 pm/s at a sigma of 31.6
    over a span of 0.0 s -- arithmetic from a pseudo-inverse, with nothing in
    the series that says anything moved per second. And a settle design over
    times that repeat can leave its exponential column an exact combination
    of the other two, where the answer returned is one of infinitely many.
    Both are now refused by name rather than answered.
    """
    with pytest.raises(ValueError, match="time base"):
        fit_drift(_estimates([(0.0, 0.0), (6e-11, 0.0), (1.2e-10, 0.0)]), [2.0, 2.0, 2.0])
    with pytest.raises(ValueError, match="rank deficient"):
        fit_drift(
            _estimates([(0.0, 0.0), (1e-11, 0.0), (2e-11, 0.0), (3e-11, 0.0)]),
            [0.0, 0.0, 0.0, 1.0],
            model="velocity+settle",
        )
    # The same four points DO carry a straight line, and it is not refused:
    # the rank test is about the design, not about a rule of thumb on times.
    line = fit_drift(
        _estimates([(0.0, 0.0), (1e-11, 0.0), (2e-11, 0.0), (3e-11, 0.0)]), [0.0, 0.0, 0.0, 1.0]
    )
    assert line.span_s == 1.0
