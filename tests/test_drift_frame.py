"""The single-frame drift estimator on synthetic frames with exact truth.

Nothing here builds a twin: every frame is arithmetic, so every number is an
error against a known answer rather than against a fixture. The twin's own
measurements live in ``tests/test_drift_single_frame_twin.py``, and DESIGN
§3.17.1 carries the envelope both files were measured for.
"""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.analysis import drift as drift_module
from autoacem.analysis.drift import (
    FramePhase,
    ScanCalibration,
    _apparent_order,
    _estimate_at,
    _halves_velocity_gap,
    _matched_to_declared,
    _phase_curvature,
    _reciprocal_peaks,
    drift_from_dwell_pair,
    drift_from_frame,
    row_phases,
)

#: The notched fixture of the dead-band test: 512 rows at 12.7 counts per
#: pixel, a fringe of 20 % contrast, and the reference declared 0.00258
#: cycles/px off the truth so the answer is a slope of -0.0162 rad/row.
_PIXEL = 1e-11
_FAST = 0.11
_SLOW_TRUE = 0.037
_SLOW_REF = 0.03958


def _tone(
    size: int = 256,
    fast: float = 0.11,
    slow: float = 0.037,
    phase: float = 0.7,
) -> np.ndarray:
    """One pure lattice fringe at a known frequency, in cycles per pixel."""
    columns = np.arange(size)[None, :]
    rows = np.arange(size)[:, None]
    return 10.0 + 4.0 * np.cos(2.0 * np.pi * (fast * columns + slow * rows) + phase)


def _counted(
    size: int,
    slow: float,
    *,
    level: float,
    contrast: float,
    seed: int,
    dead: tuple[int, int] | None = None,
) -> np.ndarray:
    """The same fringe in Poisson counts, with its reflection optionally killed.

    ``dead`` flattens the fringe across a band of rows and leaves the counts
    there: a contamination patch, a bend contour or a hole, which is a band
    whose phase is pure noise rather than a band that is missing.
    """
    columns = np.arange(size)[None, :]
    rows = np.arange(size)[:, None]
    amplitude = np.full((size, 1), contrast)
    if dead is not None:
        amplitude[dead[0] : dead[1]] = 0.0
    ideal = level * (1.0 + amplitude * np.cos(2.0 * np.pi * (_FAST * columns + slow * rows) + 0.7))
    return np.random.default_rng(seed).poisson(ideal).astype(np.float64)


def _slope(phase: FramePhase) -> float:
    weight = phase.weight**2
    design = np.stack([np.ones(phase.rows.size), phase.rows], axis=1)
    root = np.sqrt(weight)
    coefficients, *_ = np.linalg.lstsq(design * root[:, None], phase.phase_rad * root, rcond=None)
    return float(coefficients[1])


def test_a_row_phase_slope_is_the_mismatch_to_the_reference_and_nothing_else() -> None:
    """The whole measurement, on a frame whose answer is arithmetic.

    A frame carrying the fringe at ``slow_true`` demodulated against a
    reference at ``slow_ref`` has to give a phase slope of exactly
    ``2 pi (slow_true - slow_ref)`` per row. Measured error: 5.6e-11 rad/row
    against a slope of 0.0377, and a residual RMS of 3.9e-7 rad. The bound
    below is 1e-9, 18x the measured error.

    Exact on a SINGLE tone is all this says. A real frame carries several
    reflections, and where two of them share a fast-axis component the row
    DFT sums them rather than separating them — 5.2e-3 rad/row on a
    hexagonal lattice aligned to the scan, which is ``row_phases``' own
    documented limit and not the arithmetic's.
    """
    frame = _tone(slow=0.037)
    measured = row_phases(frame, _PIXEL, (0.11 / _PIXEL, 0.031 / _PIXEL))

    assert measured.rows.size == 256
    # A lower bound, and it sits far below the measurement on purpose: every
    # row of a pure tone weighs exactly 255.0, so this asserts only that no
    # row dropped out of the answer.
    assert measured.weight.min() > 0.0
    assert _slope(measured) == pytest.approx(2.0 * np.pi * (0.037 - 0.031), abs=1e-9)


def test_block_rows_sums_the_slow_axis_ramp_inside_the_block() -> None:
    """A block of rows is a 2-D kernel, not a sum of demodulated rows.

    Summing the demodulated rows and removing the ramp afterwards is what the
    block would cancel. The slope is NOT what separates the two — on a
    noiseless tone the naive version's slope is exact as well, because it
    loses coherent amplitude and not phase — so this test asserts the two
    things that do: the amplitude the block sums to, and the scatter that
    amplitude buys under noise.
    """
    frame = _tone(slow=0.037)
    truth = 2.0 * np.pi * (0.037 - 0.031)
    per_row = row_phases(frame, _PIXEL, (0.11 / _PIXEL, 0.031 / _PIXEL)).weight.mean()
    for block in (1, 4, 16, 32):
        measured = row_phases(frame, _PIXEL, (0.11 / _PIXEL, 0.031 / _PIXEL), block_rows=block)
        assert measured.rows.size == 256 // block
        # Measured over the four block sizes: 5.6e-11, 5.8e-11, 3.2e-11 and
        # 3.8e-11 rad/row from the truth, so this bound carries 17x the worst.
        assert _slope(measured) == pytest.approx(truth, abs=1e-9)

    # The coherent gain, which is where the ramp's position shows. A block of
    # 32 rows sums to 0.9405 of 32 single rows with the ramp taken out inside
    # it and to 0.1472 with it taken out afterwards, so this bar sits 2.35x
    # under the shipped number and 2.72x over the naive one. (At block 16 the
    # same pair is 0.9850 against 0.5165.)
    blocked = row_phases(frame, _PIXEL, (0.11 / _PIXEL, 0.031 / _PIXEL), block_rows=32)
    assert blocked.weight.mean() > 0.4 * 32.0 * per_row

    # And what that amplitude is worth: 24 Poisson seeds at 128 px and 8
    # counts/px, a block of 8 over a reflection 0.872 cycles/block down the
    # slow axis. Measured slope scatter 2.62e-4 rad/row shipped against
    # 1.92e-3 naive; over four disjoint sets of 24 seeds the shipped spread
    # stays inside 2.25e-4 to 2.90e-4 and the naive inside 1.54e-3 to
    # 1.92e-3, so this bound clears the worst shipped by 2.07x and the best
    # naive fails it by 2.57x.
    noisy_truth = 2.0 * np.pi * (0.109 - 0.103)
    slopes = [
        _slope(
            row_phases(
                _counted(128, 0.109, level=8.0, contrast=0.5, seed=seed),
                _PIXEL,
                (_FAST / _PIXEL, 0.103 / _PIXEL),
                block_rows=8,
            )
        )
        for seed in range(24)
    ]
    assert float(np.std(slopes, ddof=1)) < 6e-4
    assert float(np.mean(slopes)) == pytest.approx(noisy_truth, abs=6e-4)


def test_a_short_last_block_keeps_the_rows_that_do_not_fill_it() -> None:
    """A block that does not divide the frame leaves a shorter block, not a hole.

    250 rows at ``block_rows=32`` is seven full blocks and a tail of 26 rows.
    Dropping the tail — which is what a reshape does — loses 26 of 250 rows,
    10 % of the frame and 10 % of the lever arm the slope is fitted over,
    silently. Kept, the tail weighs 0.830 of a full block against the 0.8125
    its length alone would give (a shorter sum loses less to the residual
    ramp), and the slope is still exact to 1.2e-10 rad/row.
    """
    frame = _tone(size=250, slow=0.037)
    measured = row_phases(frame, _PIXEL, (0.11 / _PIXEL, 0.031 / _PIXEL), block_rows=32)

    assert measured.rows.size == 8  # a reshape gives 7, the last centred on row 207.5
    assert measured.rows[-1] == pytest.approx(236.5)  # rows 224..249, centred
    assert measured.weight[-1] == pytest.approx(0.83 * measured.weight[0], rel=0.05)
    assert _slope(measured) == pytest.approx(2.0 * np.pi * (0.037 - 0.031), abs=1e-9)


def test_a_dead_band_does_not_walk_the_unwrap_into_every_row_after_it() -> None:
    """The rows that carry the reflection are the only ones that steer the unwrap.

    A plain ``np.unwrap`` gives 100 rows of pure noise an equal vote in where
    the next 2 pi boundary is, and they take it: measured on these same eight
    seeds, seven came back wrong by 1.1x to 4.4x the whole signal (errors
    1.8e-2 to 7.1e-2 rad/row against a truth of 1.62e-2) and four with the
    wrong sign, because the step across the band was an exact multiple of
    2 pi that no per-row weight can subtract.

    Steering on the live rows and predicting the dead ones costs the band
    nothing at all: the worst of these eight is 5.8e-5 rad/row, and the same
    eight frames with NO dead band measure 6.5e-5 — the notch is no longer
    the largest error in the frame. The bound is 1.5e-4, 2.6x the worst
    measured here and 120x under the plain unwrap's worst.
    """
    truth = 2.0 * np.pi * (_SLOW_TRUE - _SLOW_REF)
    for seed in range(8):
        frame = _counted(512, _SLOW_TRUE, level=12.7, contrast=0.2, seed=seed, dead=(200, 300))
        measured = row_phases(frame, _PIXEL, (_FAST / _PIXEL, _SLOW_REF / _PIXEL))

        # The band really is dead, which is what the rest of this test relies
        # on: its rows weigh 0.116 to 0.144 of the frame's median row against
        # the live rows' 1.03, so this bar has 2.1x margin. No row of it is
        # dropped — every one comes back with a weight and a finite phase.
        band = measured.weight[200:300]
        assert float(np.median(band)) < 0.3 * float(np.median(measured.weight))
        assert measured.rows.size == 512
        assert np.all(np.isfinite(measured.phase_rad))
        assert _slope(measured) == pytest.approx(truth, abs=1.5e-4)


def test_row_phases_refuses_what_it_cannot_answer() -> None:
    frame = _tone()
    with pytest.raises(ValueError, match="2-D array"):
        row_phases(np.zeros(8), 1e-11, (1e10, 0.0))
    with pytest.raises(ValueError, match="pixel size must be positive"):
        row_phases(frame, 0.0, (1e10, 0.0))
    with pytest.raises(ValueError, match="zero spatial frequency"):
        row_phases(frame, 1e-11, (0.0, 0.0))
    with pytest.raises(ValueError, match="more rows than the frame has"):
        row_phases(frame, 1e-11, (1e10, 0.0), block_rows=1024)
    # Coercing these to 1 is what every other bad argument here is refused
    # for: the caller asked for something this function does not do.
    with pytest.raises(ValueError, match="whole number of rows"):
        row_phases(frame, 1e-11, (1e10, 0.0), block_rows=1.9)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one row"):
        row_phases(frame, 1e-11, (1e10, 0.0), block_rows=0)
    with pytest.raises(ValueError, match="at least one row"):
        row_phases(frame, 1e-11, (1e10, 0.0), block_rows=-5)


def test_a_scan_calibration_maps_a_declared_lattice_onto_the_scan() -> None:
    """``h = C^T g``: the reference as the SCAN samples it, not as the specimen holds it."""
    matrix = ((1.01, 0.005), (-0.003, 0.99))
    calibration = ScanCalibration(
        matrix=matrix,
        sigma=((1e-3, -7e-3), (2e-3, 4e-3)),
    )
    # Four different entries and one of them negative, so worst_sigma cannot
    # be confused with min, mean, sigma[0][0], or a version without the abs.
    assert calibration.worst_sigma == pytest.approx(7e-3)
    assert calibration.source == "declared"

    # The matrix is deliberately ASYMMETRIC. A symmetric one cannot tell C^T
    # from C at all, and it is the transpose that the dwell pair's calibration
    # is built on downstream.
    assert matrix[0][1] != matrix[1][0]
    mapped = calibration.to_scan([(1.0, 0.0), (0.0, 1.0)])
    assert mapped[0] == pytest.approx((1.01, 0.005))  # C g would be (1.01, -0.003)
    assert mapped[1] == pytest.approx((-0.003, 0.99))  # C g would be (0.005, 0.99)
    # The two answers differ by 8.0e-3 in the entry that carries the shear,
    # against the 1e-6 relative tolerance the two assertions above hold to.
    assert abs(mapped[0][1] - matrix[1][0]) == pytest.approx(8e-3)

    # A default calibration is the identity with an UNKNOWN sigma, and zero
    # means unknown rather than perfect: drift_from_frame refuses on it.
    assert ScanCalibration().worst_sigma == 0.0
    assert ScanCalibration().to_scan([(3e9, 1e9)])[0] == pytest.approx((3e9, 1e9))


#: The single-frame fixture: a raster the sample walks under at
#: ``DRIFT_M_PER_S``, one line every ``LINE_PERIOD_S``, carrying two
#: reflections the row demodulation separates — fast-axis components of 0.11
#: and 0.08 cycles/px in absolute value (a picture carries every reflection
#: with both signs, so the sign is not what separates them), 0.030 apart
#: against the 2/256 = 0.0078 this frame's columns resolve.
LINE_PERIOD_S = 8e-3
ORDERS = ((0.11 / _PIXEL, 0.031 / _PIXEL), (-0.08 / _PIXEL, 0.079 / _PIXEL))
DRIFT_M_PER_S = (100e-12, -50e-12)
DECLARED = ScanCalibration(sigma=((1e-4, 1e-4), (1e-4, 1e-4)))


def _sheared(
    velocity: tuple[float, float] = DRIFT_M_PER_S,
    *,
    size: int = 256,
    line_period_s: float = LINE_PERIOD_S,
    settle_m: float = 0.0,
    settle_rows: float = 250.0,
) -> np.ndarray:
    """Two fringes, sampled by a raster the sample walks under, row by row."""
    columns = np.arange(size)[None, :]
    rows = np.arange(size)[:, None]
    dx = (
        velocity[0] * line_period_s * rows / _PIXEL
        + settle_m * np.exp(-rows / settle_rows) / _PIXEL
    )
    dy = velocity[1] * line_period_s * rows / _PIXEL
    frame = np.zeros((size, size))
    for index, order in enumerate(ORDERS):
        gx, gy = order[0] * _PIXEL, order[1] * _PIXEL
        frame += 4.0 * np.cos(2.0 * np.pi * (gx * (columns - dx) + gy * (rows - dy)) + 0.3 * index)
    return 20.0 + frame


def _aperiodic(size: int = 256, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frequency = np.fft.fftfreq(size)
    radius = np.hypot(frequency[:, None], frequency[None, :])
    field = np.real(
        np.fft.ifft2(np.fft.fft2(rng.normal(size=(size, size))) * np.exp(-((radius / 0.05) ** 2)))
    )
    return 20.0 + 5.0 * field / field.std()


def test_a_declared_reference_turns_two_phase_slopes_into_a_velocity() -> None:
    """The measurement, on a frame whose truth is arithmetic.

    Measured error against the injected (+100, -50) pm/s: (4.5e-5, 1.7e-4)
    pm/s — the estimator is exact on an exactly sheared lattice, so every
    departure on the twin is the picture and not the arithmetic. The 1e-15
    bound below is 5.7x the worse of the two.
    """
    estimate = drift_from_frame(
        _sheared(),
        _PIXEL,
        LINE_PERIOD_S,
        calibration=DECLARED,
        orders=ORDERS,
    )
    assert estimate.velocity_m_per_s[0] == pytest.approx(100e-12, abs=1e-15)
    assert estimate.velocity_m_per_s[1] == pytest.approx(-50e-12, abs=1e-15)
    assert estimate.frames == 1
    assert estimate.orders_used == 2
    assert estimate.lattice_confirmed
    assert estimate.settle is None
    assert estimate.line_period_s == LINE_PERIOD_S
    assert estimate.residual_rms_rad < 1e-3  # measured 4.55e-4, so 2.2x


def test_the_bias_floor_is_the_calibration_sigma_times_pixel_over_line_period() -> None:
    """The number that says how much of the answer the scan owns.

    Reported rather than folded into sigma, because it is a bias and a sigma
    is a precision: on the twin, a pure skew of 0.001, 0.005 or 0.01 left out
    of the declared matrix and carried only in the sigma measured 1.131,
    5.071 and 10.164 pm/s of error against the 0.954, 4.768 and 9.537 this
    formula predicts (DESIGN §3.17.1).
    """
    for sigma in (1e-4, 1e-3, 1e-2):
        estimate = drift_from_frame(
            _sheared(),
            _PIXEL,
            LINE_PERIOD_S,
            calibration=ScanCalibration(sigma=((sigma, sigma), (sigma, sigma))),
            orders=ORDERS,
        )
        assert estimate.bias_floor_m_per_s == pytest.approx(sigma * _PIXEL / LINE_PERIOD_S)


def test_a_settle_is_fitted_from_one_frame_and_refused_when_it_is_not() -> None:
    """A straight line through a settling frame is a wrong velocity, not a rough one.

    Injected A = 300 pm decaying over 250 rows (2.000 s at this line period);
    recovered 302.1 pm and 2.0089 s. Fitted as a line instead, the residual
    is 0.435 rad — above the 0.3 bar — and the velocity it would have
    reported is +7.5 pm/s against a truth of +100.
    """
    frame = _sheared(settle_m=300e-12)
    estimate = drift_from_frame(
        frame, _PIXEL, LINE_PERIOD_S, calibration=DECLARED, orders=ORDERS, fit_settle=True
    )
    assert estimate.settle is not None
    amplitude, tau = estimate.settle
    assert amplitude == pytest.approx(300e-12, rel=0.05)  # measured 302.1 pm
    assert tau == pytest.approx(250 * LINE_PERIOD_S, rel=0.05)  # measured 2.0089 s
    # Measured +100.41 pm/s: 0.41 % out, and the bound is 2 %, 4.9x that.
    assert estimate.velocity_m_per_s[0] == pytest.approx(100e-12, rel=0.02)

    with pytest.raises(ValueError, match="do not follow the model"):
        drift_from_frame(frame, _PIXEL, LINE_PERIOD_S, calibration=DECLARED, orders=ORDERS)
    # And the number the refusal is protecting the caller from.
    loose = drift_from_frame(
        frame,
        _PIXEL,
        LINE_PERIOD_S,
        calibration=DECLARED,
        orders=ORDERS,
        residual_max_rad=99.0,
    )
    assert loose.residual_rms_rad == pytest.approx(0.435, abs=0.02)
    # +7.5 pm/s measured for a truth of +100, and the bound is 20, 2.7x it.
    assert loose.velocity_m_per_s[0] < 20e-12


def test_drift_from_frame_refuses_orders_it_would_have_had_to_invent() -> None:
    """The `orders=None` default measures exactly zero, so it is a refusal.

    A constant drift maps the raster affinely and an affinely mapped lattice
    is still a lattice, so the frame's own reflections carry no slope at all —
    4.5e-19 rad/row measured on the twin. A silent zero is the worst possible
    answer here: it says the sample is still.
    """
    with pytest.raises(ValueError, match="reading them off this frame"):
        drift_from_frame(_sheared(), _PIXEL, LINE_PERIOD_S, calibration=DECLARED)


def test_drift_from_frame_refuses_a_calibration_nobody_has_measured() -> None:
    """Sigma zero means unknown, not perfect."""
    with pytest.raises(ValueError, match="sigma of zero"):
        drift_from_frame(
            _sheared(), _PIXEL, LINE_PERIOD_S, calibration=ScanCalibration(), orders=ORDERS
        )


def test_drift_from_frame_refuses_a_frame_with_no_lattice() -> None:
    """No reflection, no phase — and the two-frame series is what that field is for."""
    with pytest.raises(ValueError, match="no lattice to read a phase from"):
        drift_from_frame(_aperiodic(), _PIXEL, LINE_PERIOD_S, calibration=DECLARED, orders=ORDERS)


def test_drift_from_frame_refuses_orders_the_row_dft_cannot_tell_apart() -> None:
    """Two orders that share a fast-axis component are one measurement, not two.

    ``row_phases`` selects on the fast component alone, so orders closer than
    the row DFT resolves are summed rather than separated and the 2 x 2 solve
    is then fed one number twice — with a residual that need not look wrong.
    A real cosine carries every reflection with BOTH signs, so ``+f`` and
    ``-f`` collide exactly as ``+f`` and ``+f`` do, and an order whose own
    fast component is zero collides with its own conjugate. Those are the two
    orientations an operator actually lands on: a hexagonal lattice at 0 deg
    to the fast axis has g2's fast component the exact negative of g3's, and
    at 30 deg one of them is exactly zero. Measured on a three-cosine lattice,
    the slope error there is 3.4e-1 rad/row against a signal of 1.6e-2 — 21x
    the whole answer.
    """
    # Same fast component, different slow: one demodulation, two orders.
    with pytest.raises(ValueError, match="cannot tell .* apart"):
        drift_from_frame(
            _sheared(),
            _PIXEL,
            LINE_PERIOD_S,
            calibration=DECLARED,
            orders=((0.11 / _PIXEL, 0.031 / _PIXEL), (0.11 / _PIXEL, 0.079 / _PIXEL)),
        )
    # Mirror images, which is the hexagonal lattice at 0 deg.
    with pytest.raises(ValueError, match="cannot tell .* apart"):
        drift_from_frame(
            _sheared(),
            _PIXEL,
            LINE_PERIOD_S,
            calibration=DECLARED,
            orders=((0.11 / _PIXEL, 0.031 / _PIXEL), (-0.11 / _PIXEL, 0.079 / _PIXEL)),
        )
    # An order down the slow axis alone, which is the same lattice at 30 deg:
    # it collides with its own conjugate and carries no phase slope at all.
    with pytest.raises(ValueError, match="its own conjugate"):
        drift_from_frame(
            _sheared(),
            _PIXEL,
            LINE_PERIOD_S,
            calibration=DECLARED,
            orders=((0.11 / _PIXEL, 0.031 / _PIXEL), (0.0, 0.079 / _PIXEL)),
        )
    # And the calibration is what is checked, not the declared lattice: two
    # orders a scan maps onto one fast component are refused even though the
    # specimen holds them apart.
    with pytest.raises(ValueError, match="cannot tell .* apart"):
        drift_from_frame(
            _sheared(),
            _PIXEL,
            LINE_PERIOD_S,
            calibration=ScanCalibration(
                matrix=((1.0, 0.0), (1.0, 1.0)), sigma=((1e-4, 1e-4), (1e-4, 1e-4))
            ),
            orders=((0.11 / _PIXEL, 0.0), (0.0, 0.11 / _PIXEL)),
        )


def _two_tones(
    separation_samples: float, amplitude_ratio: float, relative_phase: float, size: int = 256
) -> tuple[np.ndarray, tuple[tuple[float, float], tuple[float, float]]]:
    """A sheared frame whose two reflections sit a chosen distance apart on the fast axis.

    ``separation_samples`` is in samples of ``1/nx``, which is the unit the
    failure collapses in: the same separations at 128, 256 and 512 columns give
    worst errors of 1259, 1279 and 1289 pm/s at one sample and 0.07, 0.05 and
    0.00 at two.
    """
    fast = (0.11, 0.11 - separation_samples / size)
    orders = ((fast[0] / _PIXEL, 0.031 / _PIXEL), (fast[1] / _PIXEL, 0.079 / _PIXEL))
    amplitudes = (4.0, 4.0 / amplitude_ratio)
    columns = np.arange(size)[None, :]
    rows = np.arange(size)[:, None]
    dx = DRIFT_M_PER_S[0] * LINE_PERIOD_S * rows / _PIXEL
    dy = DRIFT_M_PER_S[1] * LINE_PERIOD_S * rows / _PIXEL
    frame = np.full((size, size), 20.0)
    for index, order in enumerate(orders):
        gx, gy = order[0] * _PIXEL, order[1] * _PIXEL
        frame += amplitudes[index] * np.cos(
            2.0 * np.pi * (gx * (columns - dx) + gy * (rows - dy)) + relative_phase * index
        )
    return frame, orders


def test_the_degeneracy_bar_is_the_hann_main_lobe_and_not_the_dft_sample() -> None:
    """Both sides of the bar, on the case that decides where it goes.

    An equal-amplitude pair is the benign special case and it is what made a
    one-sample bar look safe: at 1.5 samples it is right to 0.09 pm/s with a
    0.12 rad residual. Give the two reflections a 4:1 or 8:1 amplitude ratio —
    which any real lattice has — and the weaker one's row phase is captured by
    leakage from the stronger, both slopes come back equal, and the 2 x 2 solve
    blows the equal pair up. Swept over five amplitude ratios and four relative
    phases, the worst error is

    ====================  ==================  ===============
    separation (1/nx)     worst error (pm/s)  its residual
    ====================  ==================  ===============
    1.00                  1279.7              0.35 rad
    1.50                  1269.1              0.09
    1.75                  1265.2              0.05
    **1.85**              **1.20**            0.03
    2.00                  0.05                0.0009
    2.05                  0.22                0.005
    2.50                  0.75                0.018
    3.43 (the twin)       0.27                0.006
    ====================  ==================  ===============

    and the residual is NOT a second net over that band: at 1.25 to 1.75 the
    leaked phase is still a clean straight line, so the gate sees 0.05 to
    0.09 rad and never fires. The bar is therefore two samples — the Hann
    window's main lobe, and the far side of a cliff that falls by three orders
    of magnitude between 1.75 and 1.85 — and everything at or above it is
    right to 0.75 pm/s, under the 0.95 pm/s bias floor a declared calibration
    carries at the headline cadence.

    The price is named rather than hidden: the twin's own MoS2 over a 4 nm
    field separates its two orders by 3.43 samples, so the shipped fixture
    keeps 1.7x of margin and the same crystal over a 2 nm field is refused.
    On this measurement that refusal is the right answer.
    """
    # Below the bar, and the number the refusal is protecting the caller from.
    frame, orders = _two_tones(1.5, 8.0, 0.0)
    with pytest.raises(ValueError, match="cannot tell .* apart"):
        drift_from_frame(frame, _PIXEL, LINE_PERIOD_S, calibration=DECLARED, orders=orders)
    would_have = _estimate_at(frame, _PIXEL, LINE_PERIOD_S, orders, DECLARED, False, 99.0, 1)
    assert would_have.velocity_m_per_s[1] > 1000e-12  # +1219 pm/s for a truth of -50
    assert would_have.residual_rms_rad < 0.3  # 0.093: the gate never sees it

    # Just above the bar, at the worst amplitude ratio swept: (+99.936,
    # -49.775) pm/s, so 0.225 out. 2.05 rather than 2.00 because the bar is
    # exclusive and 0.11 - 2/256 lands a rounding under it in float64 —
    # the number the bar is worth is measured above, not on the tie.
    frame, orders = _two_tones(2.05, 16.0, 0.3)
    estimate = drift_from_frame(frame, _PIXEL, LINE_PERIOD_S, calibration=DECLARED, orders=orders)
    # The bound is 0.5 pm/s, 2.2x the measurement, and under the bias floor.
    assert abs(estimate.velocity_m_per_s[0] - 100e-12) < 0.5e-12
    assert abs(estimate.velocity_m_per_s[1] + 50e-12) < 0.5e-12

    # And the worst answer found anywhere above the bar, at 2.5 samples and
    # 16:1: -49.25 pm/s for a truth of -50, so 0.75 pm/s out. The bound is
    # 2 pm/s, 2.7x that, and it is what "above the bar is a measurement" means.
    frame, orders = _two_tones(2.5, 16.0, 1.6)
    estimate = drift_from_frame(frame, _PIXEL, LINE_PERIOD_S, calibration=DECLARED, orders=orders)
    assert abs(estimate.velocity_m_per_s[0] - 100e-12) < 2e-12
    assert abs(estimate.velocity_m_per_s[1] + 50e-12) < 2e-12


def test_the_reported_sigma_covers_the_truth_as_often_as_it_says_it_does() -> None:
    """A sigma is a promise about a frequency, so it is tested as one.

    300 draws of Gaussian noise at each of two levels, and the fraction of
    them whose 1-sigma interval contains the twin’s injected velocity. A
    correct standard error gives 0.683; measured (0.670, 0.710) at noise 0.5
    and (0.667, 0.703) at 2.0, and the mean sigma tracks the empirical scatter
    to 5 % (0.0173 against 0.0183 pm/s in x, 0.0278 against 0.0285 in y).

    This is the test an earlier version of ``_weighted_line`` would have
    failed at 1.000: it returned ``sqrt(n_rows)`` times the standard error,
    which is 16x at 256 rows, and a sigma that large reports a real
    measurement as noise. It goes through ``_estimate_at`` rather than
    ``drift_from_frame`` so that 600 fits cost 0.5 s instead of 12: the public
    function adds ``lattice_periods``, which is not what is being measured.
    """
    for noise, expected in ((0.5, (0.670, 0.710)), (2.0, (0.667, 0.703))):
        rng = np.random.default_rng(11)
        clean = _sheared()
        inside = np.zeros(2)
        draws = 300
        for _ in range(draws):
            estimate = _estimate_at(
                clean + rng.normal(0.0, noise, clean.shape),
                _PIXEL,
                LINE_PERIOD_S,
                ORDERS,
                DECLARED,
                False,
                99.0,
                1,
            )
            error = np.abs(np.asarray(estimate.velocity_m_per_s) - np.asarray(DRIFT_M_PER_S))
            inside += error <= np.asarray(estimate.sigma_m_per_s)
        coverage = inside / draws
        # Two-sided, and the band is 0.05: 0.683 +- 0.05
        # against a binomial standard error of 0.027 over 300 draws, so this
        # is 1.9 sigma of the sampling noise and the measurements above sit
        # 0.55 to 1.0 sigma from the promise.
        assert coverage[0] == pytest.approx(0.683, abs=0.05), (noise, expected)
        assert coverage[1] == pytest.approx(0.683, abs=0.05), (noise, expected)


def test_drift_from_frame_refuses_a_reference_that_cannot_give_a_vector() -> None:
    """One order, no orders, or two collinear ones is a rank-one system.

    A single reflection fixes v along its own g and leaves the component
    across it free, so the 1 x 2 solve has no unique answer and ``pinv``
    returns the minimum-norm one: measured on this frame, (+79.6, +22.4) pm/s
    for a truth of (+100, -50) — wrong by 72 pm/s in y — reported with a sigma
    of 0.003 pm/s, a confirmed lattice and a residual of 4.6e-4. That is the
    shape of thing every other refusal here exists to stop. An empty
    ``orders`` used to raise IndexError from inside the fit.
    """
    for orders in ((ORDERS[0],), ()):
        with pytest.raises(ValueError, match="two non-collinear reference orders"):
            drift_from_frame(_sheared(), _PIXEL, LINE_PERIOD_S, calibration=DECLARED, orders=orders)
    with pytest.raises(ValueError, match="collinear"):
        drift_from_frame(
            _sheared(),
            _PIXEL,
            LINE_PERIOD_S,
            calibration=DECLARED,
            orders=(ORDERS[0], (-2.0 * ORDERS[0][0], -2.0 * ORDERS[0][1])),
        )


def test_a_third_order_the_frame_does_not_carry_cannot_drag_the_answer() -> None:
    """The velocity solve is weighted by each order's own sigma, and this is why.

    Two reflections this frame really has, plus a third reference at a
    frequency it has no fringe at. The ghost order's rows carry noise, so its
    own standard error comes back 1243x the real orders' (4.8e-4 rad/row
    against 3.9e-7) and its weight is 6.4e-7 of theirs — while its weighted
    residual is nearly zero, because its rows weigh nothing, so neither the
    residual gate nor the reported residual notices it at all.

    Weighted, the answer is (+100.00006, -49.99997) pm/s: 0.11 and 0.03 of its
    own sigma from the truth. Unweighted — three rows entering the solve at
    equal weight, which is what ``pinv`` does — it is (+116.8, -194.1), out by
    144 pm/s in y at the same clean 4.6e-4 residual.
    """
    ghost = (0.041 / _PIXEL, -0.061 / _PIXEL)
    estimate = drift_from_frame(
        _sheared(), _PIXEL, LINE_PERIOD_S, calibration=DECLARED, orders=(*ORDERS, ghost)
    )
    assert estimate.orders_used == 3
    # Within its own sigma on both axes, which is the property that matters:
    # measured 0.11 and 0.03 sigma, so this bar carries 9x and 33x.
    assert abs(estimate.velocity_m_per_s[0] - 100e-12) < estimate.sigma_m_per_s[0]
    assert abs(estimate.velocity_m_per_s[1] + 50e-12) < estimate.sigma_m_per_s[1]
    # And the residual is blind to the ghost, which is why the weight has to
    # do this work: 4.6e-4 rad, the same as the two-order fit's.
    assert estimate.residual_rms_rad < 1e-3


def test_the_dwell_pair_measures_a_velocity_with_nothing_declared() -> None:
    """The design rule in one assertion: no reference frame, no small-drift moment.

    Two frames of the same synthetic field, line periods 4:1, and neither the
    lattice nor the scan declared. Measured error against the injected
    (+100, -50) pm/s: (1.8e-4, 7.2e-4) pm/s, so the 1e-14 bound below carries
    55x and 14x. The reference it earned matches the truth to 2.5e-8
    cycles/px, against a bound of 1e-6.
    """
    estimate = drift_from_dwell_pair(
        _sheared(),
        _sheared(line_period_s=LINE_PERIOD_S / 4.0),
        _PIXEL,
        LINE_PERIOD_S,
        LINE_PERIOD_S / 4.0,
    )
    assert estimate.velocity_m_per_s[0] == pytest.approx(100e-12, abs=1e-14)
    assert estimate.velocity_m_per_s[1] == pytest.approx(-50e-12, abs=1e-14)
    assert estimate.frames == 2
    assert estimate.calibration.source == "not measured (no declared lattice)"
    # The reference it earned is the lattice the frames would carry unsheared
    # — against +-g, because a real picture carries every reflection with both
    # signs and which of the two the frame's peak search lands on is not the
    # measurement: this frame's second peak comes back as -ORDERS[1].
    # Measured 2.5e-8 cycles/px for both, so the bound carries 40x.
    signed = [np.asarray(g) * _PIXEL * sign for g in ORDERS for sign in (1.0, -1.0)]
    for row in np.asarray(estimate.reference_orders_inv_m) * _PIXEL:
        assert min(float(np.hypot(*(row - g))) for g in signed) < 1e-6


def test_the_dwell_pair_measures_the_calibration_only_against_a_declared_lattice() -> None:
    """``h = C^T g`` is one product, and one product cannot name both its factors.

    Declared, the pair returns the scan's own matrix; undeclared it returns
    the identity and says so in ``source`` rather than pretending. The twin's
    real 1 % anisotropy and 0.5 % skew is where that matrix is measured
    (``tests/test_drift_single_frame_twin.py``); this synthetic scan is
    perfect, so what the declared route has to return here is the identity.
    Measured 4.2e-7 from it, so the 1e-5 bound below carries 24x.
    """
    pair = (
        _sheared(),
        _sheared(line_period_s=LINE_PERIOD_S / 4.0),
        _PIXEL,
        LINE_PERIOD_S,
        LINE_PERIOD_S / 4.0,
    )
    declared = drift_from_dwell_pair(*pair, orders=ORDERS)
    assert declared.calibration.source == "measured (dwell pair)"
    matrix = np.asarray(declared.calibration.matrix)
    assert np.abs(matrix - np.eye(2)).max() < 1e-5  # this synthetic scan IS perfect
    # A lower bound, and it sits far under its measurement on purpose: the
    # sigma this pair measures for itself is 9.1e-9, and what is asserted is
    # only that the pair priced its own consistency rather than declaring a
    # zero — which is what `drift_from_frame` refuses a calibration for.
    assert declared.calibration.worst_sigma > 0.0
    assert drift_from_dwell_pair(*pair).calibration.matrix == ((1.0, 0.0), (0.0, 1.0))


def test_the_dwell_pair_refuses_two_periods_that_separate_nothing() -> None:
    """The separation IS the ratio, so a ratio near one measures nothing."""
    with pytest.raises(ValueError, match="ratio of 1.200"):
        drift_from_dwell_pair(_sheared(), _sheared(), _PIXEL, LINE_PERIOD_S, LINE_PERIOD_S * 1.2)
    with pytest.raises(ValueError, match="both line periods must be positive"):
        drift_from_dwell_pair(_sheared(), _sheared(), _PIXEL, LINE_PERIOD_S, 0.0)
    with pytest.raises(ValueError, match="differs in shape"):
        drift_from_dwell_pair(
            _sheared(), _sheared(size=128), _PIXEL, LINE_PERIOD_S, LINE_PERIOD_S / 4.0
        )
    # And the bar itself, because a bar at or below one admits the equal pair
    # the extrapolation's denominator is T_b - T_a of.
    with pytest.raises(ValueError, match="min_period_ratio is 1.0"):
        drift_from_dwell_pair(
            _sheared(), _sheared(), _PIXEL, LINE_PERIOD_S, LINE_PERIOD_S, min_period_ratio=1.0
        )


#: Values recorded before the settling check existed, kept exactly. The
#: FFT/least-squares roundoff varies across numerical backends: the Apple
#: Silicon run differs by 5 ULP in velocity and 4.3e-13 relative in sigma.
#: Compare this cross-platform reference to 1e-12 relative; separately assert
#: exact equality with the settling check bypassed on the current platform.
_UNCHANGED_PAIR = {
    "velocity_m_per_s": ("0x1.b7ce31f4ec993p-34", "-0x1.b7cc6026d08cap-35"),
    "sigma_m_per_s": ("0x1.3d8af8fe86e4bp-50", "0x1.fcedb9dc853f3p-50"),
    "bias_floor_m_per_s": "0x1.8b3fe371247ffp-56",
    "residual_rms_rad": "0x1.dd6253789e538p-12",
    "reference_orders_inv_m": (
        ("0x1.47d3574d314b6p+33", "0x1.718c913751b66p+31"),
        ("0x1.dcd650ebee276p+32", "-0x1.d6e0788a65eb4p+32"),
    ),
}


def test_the_dwell_pair_refuses_a_settle_rather_than_drawing_a_line_through_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The extrapolation is a two-point line, and a settling column is not one.

    ``h = (T_b u_a - T_a u_b) / (T_b - T_a)`` assumes each frame's shear is
    LINEAR in the line period. A settle is the curvature that assumption
    drops, the two frames carry different amounts of it, and the reference
    therefore comes out wrong — with nothing else on the route able to see it:
    ``max_field_mismatch`` compares the two frames' fast components, which are
    wrong together, and the residual gate is quiet because the error is in the
    REFERENCE and not in the fit. Measured on the 100 pm pair below with the
    bar lifted: **+77.8 pm/s for a truth of +100** at a sigma of 0.39 — 57
    sigma — behind a residual of **0.145 rad**, half the 0.300 the gate
    refuses at. (A 300 pm settle on the same fixture does trip the residual
    gate, at 0.435 rad; the gate is a backstop for the loud cases and not a
    net for these.) With ``fit_settle=True`` the settle column absorbs what is
    left and the residual falls further still, which is why that is refused by
    name rather than fitted.

    Two tells, asked in the order of how much they see. The **velocity gap**
    between the long frame's two halves is first: measured **0.42** on the
    constant-velocity pair here and **69.6** on the settling one, against a
    bar of 3.0. The **curvature** of the phase is second, and sharper wherever
    it fires at all: **0.40, 0.39, 0.11 and 0.11** against **184 and 47**, on
    a bar of 10. The second is exercised below with the first lifted, so that
    both are tested rather than only the one that comes first.
    """
    still = (_sheared(), _sheared(line_period_s=LINE_PERIOD_S / 4.0))
    # A frame b that is four times faster in ROWS and starts from what the
    # settle has decayed to a frame later, which is the pair a column hands
    # back after a stage move.
    settling = (
        _sheared(settle_m=100e-12),
        _sheared(
            line_period_s=LINE_PERIOD_S / 4.0,
            settle_m=100e-12 * float(np.exp(-256 / 250)),
            settle_rows=250 / 4,
        ),
    )

    # The tell, both sides of the bar, before anything is refused on it.
    for frame in still:
        for seed in _reciprocal_peaks(frame, _PIXEL):
            tell = _phase_curvature(frame, _PIXEL, _apparent_order(frame, _PIXEL, seed))
            # 0.11 to 0.40 measured, so this bound carries 2.5x and the bar
            # itself is another 10x above it.
            assert tell < 1.0
    for frame in settling:
        for seed in _reciprocal_peaks(frame, _PIXEL):
            tell = _phase_curvature(frame, _PIXEL, _apparent_order(frame, _PIXEL, seed))
            # A lower bound, under the smaller of the two measurements (47.4)
            # by 1.2x, because what is claimed is that the settle shows and
            # not that it shows by any particular amount.
            assert tell > 40.0

    # The velocity gap, on the side of its bar that must not fire.
    for frame, period in ((still[0], LINE_PERIOD_S), (still[1], LINE_PERIOD_S / 4.0)):
        seeds = tuple(_apparent_order(frame, _PIXEL, g) for g in _reciprocal_peaks(frame, _PIXEL))
        # 0.42 and 0.12 measured, so this bound carries 2.4x and the 3.0 bar
        # another 3x above it.
        assert _halves_velocity_gap(frame, _PIXEL, period, seeds)[0] < 1.0

    with pytest.raises(ValueError, match="cannot fit a settle"):
        drift_from_dwell_pair(
            *still, _PIXEL, LINE_PERIOD_S, LINE_PERIOD_S / 4.0, fit_settle=True
        )
    with pytest.raises(ValueError, match="not moving at one velocity"):
        drift_from_dwell_pair(*settling, _PIXEL, LINE_PERIOD_S, LINE_PERIOD_S / 4.0)
    # And the curvature tell alone, with the velocity gap lifted, so the
    # second net is tested rather than shadowed by the first.
    with pytest.raises(ValueError, match="still settling"):
        drift_from_dwell_pair(
            *settling,
            _PIXEL,
            LINE_PERIOD_S,
            LINE_PERIOD_S / 4.0,
            settle_velocity_sigma=1e9,
        )

    # And the constant-velocity pair is what it was: both refusals are asked
    # before the extrapolation and neither touches its arithmetic.
    estimate = drift_from_dwell_pair(*still, _PIXEL, LINE_PERIOD_S, LINE_PERIOD_S / 4.0)
    with monkeypatch.context() as patch:
        patch.setattr(drift_module, "_refuse_a_settling_column", lambda *args: None)
        unrefused = drift_from_dwell_pair(*still, _PIXEL, LINE_PERIOD_S, LINE_PERIOD_S / 4.0)
    # Field by field to 1e-12, not `==`: the solve runs through BLAS, whose
    # threaded reductions on the CI runners move the last digit between two
    # calls of the same function.
    for name in ("velocity_m_per_s", "sigma_m_per_s", "bias_floor_m_per_s", "residual_rms_rad"):
        np.testing.assert_allclose(
            getattr(estimate, name), getattr(unrefused, name), rtol=1e-12, atol=0.0
        )
    np.testing.assert_allclose(
        _signed_up(estimate.reference_orders_inv_m),
        _signed_up(unrefused.reference_orders_inv_m),
        rtol=1e-12,
        atol=0.0,
    )
    assert (estimate.settle, estimate.orders_used, estimate.frames, estimate.lattice_confirmed) == (
        unrefused.settle,
        unrefused.orders_used,
        unrefused.frames,
        unrefused.lattice_confirmed,
    )
    np.testing.assert_allclose(
        estimate.velocity_m_per_s,
        tuple(float.fromhex(value) for value in _UNCHANGED_PAIR["velocity_m_per_s"]),
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        estimate.sigma_m_per_s,
        tuple(float.fromhex(value) for value in _UNCHANGED_PAIR["sigma_m_per_s"]),
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        estimate.bias_floor_m_per_s,
        float.fromhex(_UNCHANGED_PAIR["bias_floor_m_per_s"]),
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        estimate.residual_rms_rad,
        float.fromhex(_UNCHANGED_PAIR["residual_rms_rad"]),
        rtol=1e-12,
        atol=0.0,
    )
    # Up to the sign of each order: g and -g are the same lattice row, and
    # which of the two conjugate FFT peaks the search lands on is a tie-break
    # on the last digit that the Linux runners resolve the other way (the
    # velocity, sigma, floor and residual above do not depend on it).
    np.testing.assert_allclose(
        _signed_up(estimate.reference_orders_inv_m),
        _signed_up(
            [[float.fromhex(value) for value in row] for row in _UNCHANGED_PAIR["reference_orders_inv_m"]]
        ),
        rtol=1e-12,
        atol=0.0,
    )


def _signed_up(orders) -> np.ndarray:
    """Each reciprocal order with its first non-zero component made positive."""
    rows = np.asarray(orders, dtype=np.float64)
    lead = np.where(rows[:, 0] != 0.0, rows[:, 0], rows[:, 1])
    return rows * np.where(lead < 0.0, -1.0, 1.0)[:, None]


def test_a_fit_with_no_usable_order_refuses_instead_of_reporting_a_confident_zero() -> None:
    """The one place a weighted solve answers a question nobody asked it.

    Every order's standard error is the weight the velocity solve divides by,
    and a non-finite one means that order carries no phase at all — no rows
    with any of the reflection in them, so no lever arm to fit a slope over.
    With EVERY order in that state the weights are all zero, the normal matrix
    is zero, and ``pinv`` of a zero matrix is a zero matrix: the fit used to
    return a velocity of exactly (0, 0) with a sigma of exactly (0, 0) and a
    residual of 0.0, which reads as an infinitely precise measurement of a
    stationary sample. It is a null answer wearing a
    sigma (DESIGN §3.17.1), and it is refused by name.
    """
    flat = np.full((256, 256), 20.0)
    with pytest.raises(ValueError, match="no reference order in this frame carries a phase"):
        _estimate_at(flat, _PIXEL, LINE_PERIOD_S, ORDERS, DECLARED, False, 0.3, 1)


def test_the_calibration_solve_refuses_a_lattice_it_cannot_match_this_frame_to() -> None:
    """``H = G C`` is a statement about MATCHED rows, and nothing supplies the match.

    The earned rows come from the frame's own peak search, in its own order and
    with whichever of ``+-g`` the spectrum's brightest sample landed on — this
    fixture's second peak is ``-ORDERS[1]`` — so the pairing is measured
    against the declared lattice rather than assumed. Unmatched, the solve
    returns ((0.556, 0.438), (1.576, -0.556)) for a scan that is exactly the
    identity: not a large error, a different matrix.

    What cannot be matched is refused instead of solved, and there are three
    of those: fewer than two declared orders (``C`` is four numbers), a
    reflection no declared order comes within a quarter of its own length of,
    and a matched set that spans one direction.
    """
    pair = (_sheared(), _sheared(line_period_s=LINE_PERIOD_S / 4.0), _PIXEL, LINE_PERIOD_S)
    with pytest.raises(ValueError, match="at least two declared specimen orders"):
        drift_from_dwell_pair(*pair, LINE_PERIOD_S / 4.0, orders=(ORDERS[0],))
    # A lattice this frame does not carry: the nearest declared order is 0.96
    # of |h| away, against the 0.25 the match allows.
    with pytest.raises(ValueError, match="of its own length from the nearest"):
        drift_from_dwell_pair(*pair, LINE_PERIOD_S / 4.0, orders=((1e9, 0.0), (0.0, 1e9)))
    # Two reflections 11.4 degrees apart and a declared pair that is one
    # direction twice: each earned row matches to within 0.0995 of its own
    # length and the matched design is rank one, so C has no unique answer.
    with pytest.raises(ValueError, match="span one direction"):
        _matched_to_declared(((1e10, 1e9), (1e10, -1e9)), ((1e10, 0.0), (2e10, 0.0)))


def test_the_pair_s_sigma_covers_the_truth_as_often_as_it_says_it_does() -> None:
    """A sigma is a promise about a frequency, and the pair's promise is not the fit's.

    The fit inside ``_estimate_at`` sees ONE frame's row phases against a
    reference it is handed, so its standard error prices that frame's noise.
    The pair's velocity is ``(u_b - u_a) / (T_b - T_a)``: both frames' noise,
    amplified by the extrapolation's lever arm. Shipped without the
    :func:`_extrapolation_leverage` factor, this same Monte Carlo measured a
    coverage of 0.375 at the period ratio of 4 this route runs at and 0.115 at
    the 1.25 it admits — a sigma 1.9x and 7.1x too small, in the direction
    that makes a close pair look significant when it is not.

    300 draws of Gaussian noise on BOTH frames at each of two ratios, and the
    fraction whose 1-sigma interval contains the truth. Measured (0.720,
    0.680) at ratio 4 and (0.670, 0.667) at 1.5, against the 0.683 a standard
    error promises — the worst of the four is 0.037 away, inside the 0.05 band
    the single-frame coverage test uses and 1.4x inside it.

    128 px rather than the file's usual 256 because 600 pair estimates is the
    expensive thing here: 5.4 s at 128 against 16 s at 256, for the same
    arithmetic and a better-centred answer (at 256 the worst of the same four
    is 0.046).
    """
    for ratio, expected in ((4.0, (0.720, 0.680)), (1.5, (0.670, 0.667))):
        rng = np.random.default_rng(11)
        clean_a = _sheared(size=128)
        clean_b = _sheared(size=128, line_period_s=LINE_PERIOD_S / ratio)
        inside = np.zeros(2)
        draws = 300
        for _ in range(draws):
            estimate = drift_from_dwell_pair(
                clean_a + rng.normal(0.0, 0.5, clean_a.shape),
                clean_b + rng.normal(0.0, 0.5, clean_b.shape),
                _PIXEL,
                LINE_PERIOD_S,
                LINE_PERIOD_S / ratio,
                # The two settle gates are lifted, for the same reason the
                # single-frame coverage test above passes `99.0` as its
                # residual bar: a test that measures a STANDARD ERROR is not
                # measuring a gate. The velocity gap is a 3-sigma bar and
                # these frames are pure noise, so it refuses 1 % of draws by
                # construction — measured, 3 of 300 at each ratio — and those
                # three are no more wrong than the rest (0.5 to 2.0 sigma
                # against the others' 0.03 to 3.7). Leaving them on would
                # measure the coverage of a censored sample.
                settle_velocity_sigma=1e9,
                settle_curvature_sigma=1e9,
            )
            error = np.abs(np.asarray(estimate.velocity_m_per_s) - np.asarray(DRIFT_M_PER_S))
            inside += error <= np.asarray(estimate.sigma_m_per_s)
        coverage = inside / draws
        assert coverage[0] == pytest.approx(0.683, abs=0.05), (ratio, expected)
        assert coverage[1] == pytest.approx(0.683, abs=0.05), (ratio, expected)


def test_the_pair_s_sigma_is_the_fit_s_times_the_extrapolation_s_lever() -> None:
    """The factor itself, on one pair, so a change to it fails here first.

    ``sqrt(2) * T_a / |T_b - T_a|``: sqrt(2) because both frames carry noise
    and the lever because the reference is an extrapolation to zero line
    period. It is 1.886 at a ratio of 4, 7.071 at the 1.25 the route admits
    and 0.471 when the SHORT frame is passed first — which is the same formula
    and not a special case, since the fit then runs on the short frame and its
    own sigma is already 4x larger.

    Asserted as a RATIO. The sigmas on this fixture are of order 1e-15 m/s and
    ``pytest.approx`` keeps its default ``abs=1e-12`` however small ``rel``
    is, so comparing the sigmas themselves passed with the lever set to 1.0,
    0.0 or 500.0 — a test that could not fail. The ratio is of order one and
    the same tolerance is then worth what it says.
    """
    a = _sheared()
    for ratio in (4.0, 2.0, 1.25):
        b = _sheared(line_period_s=LINE_PERIOD_S / ratio)
        pair = drift_from_dwell_pair(a, b, _PIXEL, LINE_PERIOD_S, LINE_PERIOD_S / ratio)
        # The pair's own consistency, declared, so the two floors differ by the
        # lever and by nothing else.
        consistency = pair.calibration.worst_sigma
        alone = _estimate_at(
            a,
            _PIXEL,
            LINE_PERIOD_S,
            pair.reference_orders_inv_m,
            ScanCalibration(sigma=((consistency, consistency), (consistency, consistency))),
            False,
            0.3,
            1,
        )
        lever = np.sqrt(2.0) * ratio / (ratio - 1.0)
        for axis in (0, 1):
            assert pair.sigma_m_per_s[axis] / alone.sigma_m_per_s[axis] == pytest.approx(
                lever, rel=1e-9
            )
        # The floor takes the same lever, and it is asserted the same way.
        assert pair.bias_floor_m_per_s / alone.bias_floor_m_per_s == pytest.approx(lever, rel=1e-9)
