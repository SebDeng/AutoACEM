"""Focus scored two ways, and a vertex that knows what it cost.

Pure numpy: no twin, no microscope, no I/O. The twin's own envelope for the
same functions is `tests/test_focus_twin.py`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.analysis.focus import (
    FocusEstimate,
    focus_estimate,
    parabola_vertex,
    ring_power,
    vertex_sigma,
)


def _sinusoid(n: int, pixel_size_m: float, k_inv_m: float, angle_rad: float) -> np.ndarray:
    axis = np.arange(n) * pixel_size_m
    x = axis[None, :]
    y = axis[:, None]
    phase = 2.0 * math.pi * k_inv_m * (x * math.cos(angle_rad) + y * math.sin(angle_rad))
    return 1.0 + 0.2 * np.cos(phase)


def test_a_ring_finds_the_frequency_it_was_pointed_at() -> None:
    # A single spatial frequency puts essentially all of its AC power in a
    # ring that contains it and next to none in one that does not.
    pixel = 31.25e-12
    frame = _sinusoid(128, pixel, 0.633e10, 0.7)
    inside = ring_power(frame, pixel, 0.633e10, 0.10e10)
    outside = ring_power(frame, pixel, 0.300e10, 0.10e10)
    # This fixture is NOT periodic in its own box -- 0.633e10 1/m at 0.7 rad
    # is 19.37 x 16.31 cycles across 4 nm -- so the FFT leaks, and 5.2 % of
    # the AC power lands outside a +-0.10e10 band. Measured 0.94798 (a
    # deterministic fixture, no rng): 0.90 is a lower bound 5 % under it.
    # An exactly periodic sinusoid, e.g. 20 x 16 cycles, reads 1.0000000000.
    assert inside > 0.90
    # ...and the leakage is what the far ring reads too: measured 4.885e-4,
    # bounded at 1e-3, which is 2.0x the measurement.
    assert outside < 1e-3
    # Whatever the leakage, the ring that holds the frequency reads three
    # orders of magnitude above the one that does not: re-measured 1940x,
    # bounded at 1000x, a lower bound 1.94x under the measurement.
    assert inside > 1000.0 * outside


def test_a_ring_reports_nothing_when_there_is_no_ac_power() -> None:
    flat = np.full((64, 64), 7.0)
    assert ring_power(flat, 31.25e-12, 0.633e10, 0.10e10) == 0.0


def test_ring_power_refuses_a_band_that_is_not_a_band() -> None:
    frame = np.zeros((32, 32))
    with pytest.raises(ValueError, match="pixel_size_m"):
        ring_power(frame, 0.0, 0.633e10, 0.1e10)
    with pytest.raises(ValueError, match="width_inv_m"):
        ring_power(frame, 31.25e-12, 0.633e10, 0.0)
    with pytest.raises(ValueError, match="g_inv_m"):
        ring_power(frame, 31.25e-12, 0.0, 0.1e10)
    with pytest.raises(ValueError, match="two-dimensional"):
        ring_power(np.zeros(32), 31.25e-12, 0.633e10, 0.1e10)


def test_ring_power_refuses_a_band_its_frame_cannot_represent() -> None:
    # 0.0 is reserved for "nothing varies at this frequency". A band the FFT
    # grid cannot reach is a MISCONFIGURATION -- a 20 nm field over 128 px
    # puts Nyquist below the {110} g -- and answering it with 0.0 would read
    # as a physics failure at every defocus. Same convention as
    # tests/test_twin_samples.py's "spectral band lies outside the FFT grid".
    frame = np.random.default_rng(7).normal(size=(128, 128))
    pixel = 31.25e-12  # Nyquist 1.6e10 1/m; the grid's corner reaches 2.26e10
    with pytest.raises(ValueError, match="selects no pixel"):
        ring_power(frame, pixel, 4.0e10, 0.1e10)
    # A 20 nm field over 128 px: Nyquist 3.2e9, below the {110} g of 6.33e9.
    with pytest.raises(ValueError, match="selects no pixel"):
        ring_power(frame, 20e-9 / 128, 1.0 / 1.58e-10, 0.10e10)
    # ...and the band just inside the grid still answers.
    assert ring_power(frame, pixel, 1.5e10, 0.1e10) > 0.0


def test_the_vertex_of_an_exact_parabola_is_exact() -> None:
    a, b, c = -1.24e17, 4.2e7, 1.76
    xs = (-2e-9, 0.0, 2e-9)
    probes = [(x, a * x * x + b * x + c) for x in xs]
    vertex, curvature = parabola_vertex(probes)
    assert vertex == pytest.approx(-b / (2.0 * a), rel=1e-9)
    assert curvature == pytest.approx(a, rel=1e-9)


def test_a_vertex_needs_three_distinct_points_and_a_real_curvature() -> None:
    with pytest.raises(ValueError, match="exactly three"):
        parabola_vertex([(0.0, 1.0), (1.0, 2.0)])
    with pytest.raises(ValueError, match="distinct"):
        parabola_vertex([(0.0, 1.0), (0.0, 2.0), (1.0, 3.0)])
    with pytest.raises(ValueError, match="no curvature"):
        # Three collinear points: a straight line has no vertex, and the
        # closed form would divide by zero rather than say so.
        parabola_vertex([(-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)])


def test_a_vertex_that_brackets_a_trough_is_refused_by_its_curvature() -> None:
    # Autofocus is the MAXIMUM of its metric. A triple bracketing a trough --
    # what a hill climb that started beyond the ring metric's transfer zero
    # hands over -- determines a perfectly good vertex, and returning it would
    # report the metric's WORST point with a tidy sigma beside it. Both the
    # geometric entry point and the estimate refuse, and both name the number.
    trough = [(-2e-9, 0.30), (0.0, 0.05), (2e-9, 0.35)]
    with pytest.raises(ValueError, match="negative curvature") as raised:
        parabola_vertex(trough)
    assert "+6.8750e+16" in str(raised.value)  # the curvature itself, not just the word
    with pytest.raises(ValueError, match="negative curvature"):
        focus_estimate(trough, metric="ring_power", metric_sigma=0.00435)
    # A FLAT triple has no curvature to have a sign at all, and says which.
    flat = [(-2e-9, 1.0), (0.0, 1.0), (2e-9, 1.0)]
    with pytest.raises(ValueError, match="no curvature") as raised:
        parabola_vertex(flat)
    assert "+0.0000e+00" in str(raised.value)
    with pytest.raises(ValueError, match="no curvature"):
        focus_estimate(flat, metric="normalized_variance", metric_sigma=0.00435)
    # The peak this same triple is a trough of is answered, so the refusal is
    # about the SIGN and not about the numbers.
    peak = [(-2e-9, 0.30), (0.0, 0.55), (2e-9, 0.35)]
    assert parabola_vertex(peak)[1] < 0.0


def test_the_propagated_sigma_matches_a_monte_carlo() -> None:
    # The vertex is a nonlinear function of three metric values, so its sigma
    # is a first-order propagation of theirs. Checked against 20000 draws at
    # the twin's own operating point: nv = 1.3506 / 1.7645 / 1.1833 at
    # C1 = -2 / 0 / +2 nm with a metric sigma of 0.00435. That triple is this
    # file's own, measured before the sweep of DESIGN section 3.19, whose
    # TABLE 1 -- not table 2, which is the vertex ladder -- reads
    # 1.3508 / 1.7680 / 1.1816 at the same three defocuses: 0.2 % away, and
    # far inside anything this propagation can see. What is asserted here is
    # arithmetic on a triple, not the twin's curve.
    probes = [(-2e-9, 1.3506), (0.0, 1.7645), (2e-9, 1.1833)]
    sigma_metric = 0.00435
    predicted = vertex_sigma(probes, sigma_metric)
    rng = np.random.default_rng(4242)
    draws = []
    for _ in range(20000):
        noisy = [(x, y + rng.normal(0.0, sigma_metric)) for x, y in probes]
        draws.append(parabola_vertex(noisy)[0])
    observed = float(np.std(draws, ddof=1))
    # Measured: predicted 6.44 pm, observed 6.5 pm. 15 % is 10x the gap.
    assert predicted == pytest.approx(observed, rel=0.15)


def test_the_propagated_sigma_survives_a_vertex_far_off_centre() -> None:
    # The symmetric triple above CANNOT see the second gradient term. Its
    # vertex sits 168 pm from the centre probe, and dropping
    # `(b / 2a^2) * da/dy` there moves the answer only 4.0 % -- inside that
    # test's own 15 %. Push the vertex out to 646 pm, which is what a first
    # pass hands a refinement, and the same omission reads 33.7 % low.
    probes = [(-2e-9, 1.0), (0.0, 1.7645), (2e-9, 1.6)]
    sigma_metric = 0.00435
    assert parabola_vertex(probes)[0] == pytest.approx(645.9e-12, rel=1e-3)
    predicted = vertex_sigma(probes, sigma_metric)
    rng = np.random.default_rng(20260907)
    draws = [
        parabola_vertex([(x, y + rng.normal(0.0, sigma_metric)) for x, y in probes])[0]
        for _ in range(20000)
    ]
    observed = float(np.std(draws, ddof=1))
    # Measured: predicted 9.9361 pm, 20000 draws give 9.9838 pm -- a 0.48 %
    # gap. The bound is 5 %, which is 10x that gap AND 6.7x UNDER the 33.7 %
    # error of a vertex_sigma missing its second term, so unlike the
    # symmetric case this assertion discriminates.
    assert predicted == pytest.approx(observed, rel=0.05)
    # Sigma is linear in the metric's own sigma, which the first-order
    # propagation requires and a second-order one would not give.
    assert vertex_sigma(probes, 10.0 * sigma_metric) == pytest.approx(10.0 * predicted)


def test_a_focus_estimate_carries_the_step_it_was_measured_at() -> None:
    probes = [(-2e-9, 1.3506), (0.0, 1.7645), (2e-9, 1.1833)]
    estimate = focus_estimate(probes, metric="normalized_variance", metric_sigma=0.00435)
    assert isinstance(estimate, FocusEstimate)
    assert estimate.step_m == pytest.approx(2e-9)
    assert estimate.metric == "normalized_variance"
    assert estimate.curvature < 0.0  # a maximum, not a minimum
    assert estimate.c1_m == pytest.approx(-0.1681e-9, abs=1e-12)
    assert estimate.probes == ((-2e-9, 1.3506), (0.0, 1.7645), (2e-9, 1.1833))
    # An UNEVEN triple has no single step, and the field says so rather than
    # inventing one: a number that cannot be compared with the next run's is
    # worse than no number.
    uneven = focus_estimate(
        [(-1e-9, 1.68), (0.0, 1.7645), (3e-9, 0.74)],
        metric="normalized_variance",
        metric_sigma=0.00435,
    )
    assert math.isnan(uneven.step_m)
