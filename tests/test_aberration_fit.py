"""The estimator, against data the model itself made, and against its own refusals.

Two things this file establishes that no twin test can.

First, that the ARITHMETIC is right: on a pattern built from the model's own
forward equation the fit recovers every parameter to floating-point noise.
Anything the twin rows in `tests/test_aberration_twin.py` are out by is
therefore a MODEL bias -- the first-order lune approximation, the aperture
ramp, the vacancy diffuse -- and not an optimiser that stopped early.

Second, that the reported sigma is honest WHEN THE MODEL IS THE TRUTH. On
Poisson draws of a synthetic pattern the errors sit inside 2.3 sigma, which is
exactly the criterion DESIGN section 3.17 had to withdraw for the drift fit --
and it is satisfiable here for the one reason that makes it meaningful: the
generating model and the fitted model are the same equation. On the twin they
are not, and the twin's rows assert bias and sigma separately.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autoacem.analysis.aberration import (
    AberrationFit,
    DiscGeometry,
    fit_aberrations,
    hexagonal_orders,
)
from autoacem.physics.aberrations import CONTROL_NAMES, Aberrations, chi

HT_V = 80e3
ALPHA = 30e-3
A_MOS2_M = 3.160e-10
PIXEL_RAD = 2.0 * 100e-3 / 1024
OFFSETS_M = (0.0, 20e-9, 40e-9)
TRUTH = Aberrations(
    c1_m=1.0e-9,
    a1_m=complex(0.7e-9, -0.7e-9),
    b2_m=complex(40e-9, 20e-9),
    a2_m=complex(-30e-9, 50e-9),
)


@pytest.fixture(scope="module")
def geometry() -> DiscGeometry:
    orders, labels = hexagonal_orders(
        A_MOS2_M, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=3
    )
    return DiscGeometry(
        aperture_rad=ALPHA,
        ht_v=HT_V,
        angular_pixel_rad=(PIXEL_RAD, PIXEL_RAD),
        shape=(1024, 1024),
        orders_inv_m=orders,
        order_labels=labels,
        edge_margin_rad=8 * PIXEL_RAD,
    )


def _synthetic(
    geometry: DiscGeometry,
    aberrations: Aberrations,
    offsets: tuple[float, ...],
    *,
    poisson_rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Patterns built from the model's OWN forward equation, at known offsets.

    A flat 100-count direct disc, and per lune a deterministic amplitude and
    phase standing in for the structure factor and the probe's position.
    """
    wx, wy = geometry.angles()
    lam = geometry.wavelength_m
    direct, masks = geometry.masks_at(wx, wy)
    out: list[np.ndarray] = []
    for offset in offsets:
        ab = replace(aberrations, c1_m=aberrations.c1_m + offset)
        base = chi(wx, wy, ab, lam)
        image = np.where(direct, 100.0, 0.0)
        for index, (label, (tx, ty)) in enumerate(
            zip(geometry.order_labels, geometry.order_angles_rad())
        ):
            phase = base - chi(wx - tx, wy - ty, ab, lam)
            amplitude = 6.0 + 0.4 * index
            image = image + np.where(
                masks[label], 1.0 + amplitude * np.cos(phase + 0.3 * index), 0.0
            )
        if poisson_rng is not None:
            image = poisson_rng.poisson(np.clip(image, 0.0, None)).astype(np.float64)
        out.append(image)
    return out


def test_the_fit_is_exact_on_data_the_model_itself_made(geometry: DiscGeometry) -> None:
    patterns = _synthetic(geometry, TRUTH, OFFSETS_M)
    result = fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=4)
    assert isinstance(result, AberrationFit)
    # Measured through this tree: 1 - R^2 = 9.391e-30 in 8
    # iterations, and the largest error over the seven controls is 1.3e-23 m.
    # The bounds are 1e-20, 10 fm on the first-order terms and 100 fm on the
    # odd ones -- ten orders of magnitude above the measurement, because what
    # is asserted is "exact to floating point" and not a tolerance.
    assert result.residual < 1e-20
    got = result.aberrations
    assert got.c1_m == pytest.approx(TRUTH.c1_m, abs=1e-14)
    assert got.a1_m == pytest.approx(TRUTH.a1_m, abs=1e-14)
    assert got.b2_m == pytest.approx(TRUTH.b2_m, abs=1e-13)
    assert got.a2_m == pytest.approx(TRUTH.a2_m, abs=1e-13)
    assert result.orders_used == 18
    assert result.patterns == 3
    assert result.frame_rotation_rad == 0.0


def test_the_sigma_is_honest_when_the_model_is_the_truth(geometry: DiscGeometry) -> None:
    rng = np.random.default_rng(7)
    patterns = _synthetic(geometry, TRUTH, OFFSETS_M, poisson_rng=rng)
    result = fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=4)
    truth = {
        "C1": TRUTH.c1_m,
        "A1.x": TRUTH.a1_m.real,
        "A1.y": TRUTH.a1_m.imag,
        "B2.x": TRUTH.b2_m.real,
        "B2.y": TRUTH.b2_m.imag,
        "A2.x": TRUTH.a2_m.real,
        "A2.y": TRUTH.a2_m.imag,
    }
    got = result.aberrations.to_controls()
    for name in CONTROL_NAMES:
        sigma = result.sigma[name]
        assert sigma > 0.0
        # Re-measured worst case 2.26 sigma (B2.y: +2042 pm against a 902 pm
        # sigma; B2.x is -415 pm against 908). Over seeds 8 and 9 the worst
        # falls to 1.26 and 0.95. Four sigma is 1.8x the worst seen, and it is
        # asserted at all ONLY because the generating model IS the fitted
        # model -- see this file's docstring and DESIGN section 3.19.
        assert abs(got[name] - truth[name]) < 4.0 * sigma, name


def test_one_pattern_cannot_tell_chi_from_minus_chi_and_is_refused(
    geometry: DiscGeometry,
) -> None:
    patterns = _synthetic(geometry, TRUTH, (0.0,))
    with pytest.raises(ValueError, match="at least two"):
        fit_aberrations(patterns, geometry, defocus_offsets_m=(0.0,), stride=8)
    # ...and a series that never MOVED the defocus is the same degeneracy
    # wearing three patterns.
    three = _synthetic(geometry, TRUTH, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="one defocus"):
        fit_aberrations(three, geometry, defocus_offsets_m=(0.0, 0.0, 0.0), stride=8)


def test_the_degeneracy_the_refusal_exists_for_is_exact(geometry: DiscGeometry) -> None:
    # Not a hypothetical. With one free phase per lune, negating the WHOLE
    # aberration vector is absorbed by negating every phase, so the two cost
    # exactly the same -- measured bit-for-bit at four defocus values on one
    # pattern (DESIGN section 3.19). `_profiled_cost` is the private entry the
    # refusal above protects, exposed here so the reason is testable.
    from autoacem.analysis.aberration import _Design, _profiled_cost

    patterns = _synthetic(geometry, TRUTH, (0.0,))
    design = _Design(geometry, stride=8)
    flat = [patterns[0].ravel()[design.index]]
    for c1 in (1e-9, 2e-9):
        plus = _profiled_cost(np.array([c1, 0, 0, 0, 0, 0, 0, 0]), design, flat, (0.0,))
        minus = _profiled_cost(np.array([-c1, 0, 0, 0, 0, 0, 0, 0]), design, flat, (0.0,))
        assert plus == minus


def test_a_held_term_is_absent_from_the_sigma_mapping(geometry: DiscGeometry) -> None:
    patterns = _synthetic(geometry, TRUTH, OFFSETS_M)
    result = fit_aberrations(
        patterns, geometry, defocus_offsets_m=OFFSETS_M, fit=("C1", "A1"), stride=8
    )
    # ``sigma`` is a mapping keyed by CONTROL_NAMES. A
    # parameter that was HELD has no error bar, so it is not in the mapping --
    # never a zero or a NaN standing in for one.
    assert set(result.sigma) == {"C1", "A1.x", "A1.y"}
    assert result.aberrations.b2_m == 0j
    assert result.c3_m is None and result.c3_sigma_m is None


def test_the_fit_refuses_what_it_cannot_read(geometry: DiscGeometry) -> None:
    patterns = _synthetic(geometry, TRUTH, OFFSETS_M)
    with pytest.raises(ValueError, match="one offset per pattern"):
        fit_aberrations(patterns, geometry, defocus_offsets_m=(0.0, 20e-9), stride=8)
    with pytest.raises(ValueError, match="shape"):
        fit_aberrations(
            [patterns[0], patterns[1], np.zeros((64, 64))],
            geometry,
            defocus_offsets_m=OFFSETS_M,
            stride=8,
        )
    with pytest.raises(ValueError, match="nothing to fit"):
        fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, fit=(), stride=8)
    with pytest.raises(ValueError, match="unknown aberration group"):
        fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, fit=("C1", "A9"), stride=8)
    with pytest.raises(ValueError, match="stride"):
        fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=0)


def test_a_geometry_with_no_orders_is_refused_rather_than_fitted(
    geometry: DiscGeometry,
) -> None:
    # `hexagonal_orders` refuses `shells=0` at its own door, but a
    # `DiscGeometry` can be built with an empty order set directly -- and then
    # the design matrix is two nuisance columns, the aberrations touch nothing
    # in it, and the fit returns the C1 grid's starting point with an error
    # bar. A measurement of nothing, formatted as a measurement.
    patterns = _synthetic(geometry, TRUTH, OFFSETS_M)
    bare = replace(geometry, orders_inv_m=(), order_labels=())
    with pytest.raises(ValueError, match="no orders at all"):
        fit_aberrations(patterns, bare, defocus_offsets_m=OFFSETS_M, stride=8)


def test_a_singular_jacobian_is_refused_rather_than_given_a_nan_error_bar(
    geometry: DiscGeometry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A singular normal matrix ends the run by name instead of by NaN.

    Injected rather than provoked, and the measurement below is why: a
    genuinely degenerate series -- patterns lying exactly in the span of the
    two nuisance background columns, where the lunes explain NOTHING -- does
    not reach this branch at all. Its profiled residual is 4e-28 instead of
    zero, so the finite-difference Jacobian is rounding noise instead of zero,
    the normal matrix inverts, and the fit reports C1 = -3.00 nm with an
    0.009 pm sigma on data that carries no aberration information whatever.

    **No recipe guard catches that**, and an earlier version of this docstring
    said one did. Re-run through `MeasureAberrations`' four bounds on exactly
    those patterns: overlap 0.4812 (bar 0.2), azimuth contrast 0.7209 (bar
    0.02), converged True, residual 1.6e-29 (bar 0.995). They cannot:
    `max_residual` is an UPPER bound -- "the fit explained nothing" -- so a
    residual of 1.6e-29 sails through it, and `min_overlap_fraction` is a
    property of the geometry that never looks at the data. A fit that explains
    its data perfectly with no aberration information in it is the one shape
    none of the four is cut for; catching it would take a LOWER bound on the
    residual, or a check that the fitted cos/sin lune columns carry
    non-trivial weight. Neither exists today.

    What IS here is the other branch: when numpy does declare the matrix
    singular, the caller gets a refusal and not `sigma["C1"] = nan`, which
    fails every comparison it is put in silently.
    """
    patterns = _synthetic(geometry, TRUTH, OFFSETS_M)

    def _singular(_matrix: np.ndarray) -> np.ndarray:
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(np.linalg, "inv", _singular)
    with pytest.raises(ValueError, match="singular"):
        fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=8)


def test_a_fit_says_whether_it_converged_or_ran_out_of_iterations(
    geometry: DiscGeometry,
) -> None:
    patterns = _synthetic(geometry, TRUTH, OFFSETS_M)
    done = fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=8)
    assert done.converged is True
    # One iteration is not enough to reach a minimum from the C1 grid's
    # starting point, and the answer is then wherever Levenberg-Marquardt was
    # standing when the budget ran out -- reported with a sigma from that same
    # half-finished Jacobian. `converged` is what tells the two apart.
    stopped = fit_aberrations(
        patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=8, max_iterations=1
    )
    assert stopped.converged is False
    assert stopped.iterations == 1


def test_a_series_at_one_defocus_is_refused_however_many_frames_it_has(
    geometry: DiscGeometry,
) -> None:
    # The general form of the two-pattern refusal: what breaks the chi -> -chi
    # degeneracy is two DISTINCT applied defocus values, not two frames.
    patterns = _synthetic(geometry, TRUTH, OFFSETS_M)
    with pytest.raises(ValueError, match="distinct defocus value"):
        fit_aberrations(
            patterns, geometry, defocus_offsets_m=(20e-9, 20e-9, 20e-9), stride=8
        )
    # Two of the three sharing a value is still a series: two distinct values
    # are enough, and the estimator does not require three.
    result = fit_aberrations(
        patterns, geometry, defocus_offsets_m=(0.0, 0.0, 40e-9), fit=("C1",), stride=8
    )
    assert result.patterns == 3
    # ...and it ANSWERED, which `patterns` alone does not say -- that field is
    # the length of the sequence this test handed in. Measured on these
    # patterns: C1 = +0.952 nm against the truth's +1.000, 48 pm out because
    # A1, B2 and A2 are all HELD here and their signal has nowhere to go but
    # into the one free parameter. 0.15 nm is 3.1x that error.
    assert result.aberrations.c1_m == pytest.approx(TRUTH.c1_m, abs=0.15e-9)


def test_a_c1_outside_the_search_window_is_refused_rather_than_answered(
    geometry: DiscGeometry,
) -> None:
    """The coarse grid's minimum at the search edge is a refusal, not a start.

    The grid is the only thing that decides which trough of the fringe-count
    landscape Levenberg-Marquardt lands in, so a minimum sitting ON the edge
    means the cost was still falling where the grid ran out and the truth is
    outside the window. Started from the edge anyway, the fit answers a
    plausible number with a picometre error bar and every recipe guard green
    (DESIGN section 3.19, table 4c).

    Both halves are asserted here because the guard has to be about the
    WINDOW and not about the data: the same patterns, with a search wide
    enough to hold their C1, are answered exactly -- this is the model's own
    forward equation, so the only thing standing between the fit and the
    truth was the grid.
    """
    patterns = _synthetic(geometry, replace(TRUTH, c1_m=12e-9), OFFSETS_M)
    with pytest.raises(ValueError, match="C1 capture range"):
        fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=8)
    widened = fit_aberrations(
        patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=8, c1_search_m=16e-9
    )
    # The same bound the exactness test above uses, on the same forward model.
    assert widened.aberrations.c1_m == pytest.approx(12e-9, abs=1e-14)
    assert widened.aberrations.a1_m == pytest.approx(TRUTH.a1_m, abs=1e-14)
