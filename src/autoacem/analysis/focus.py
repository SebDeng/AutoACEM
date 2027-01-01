"""Focus, scored two ways, and a vertex that reports the step it came from.

Pure numpy, no instrument knowledge, no side effects -- these run inside
``Compute`` plan steps like everything else in this package, and what they
know about the picture arrives as ``pixel_size_m`` rather than as a ``Frame``.

Two metrics, because they fail differently and a disagreement is information
(DESIGN section 3.19):

* **Normalized variance** (``plans.metrics.normalized_variance``, unchanged and
  not duplicated here) is the instrument. Measured on the twin at 100 us
  (DESIGN section 3.19 table 1) it runs .0300 at ``C1 = -8 nm`` through 1.7680
  at focus and back to .0300 at +8 nm -- monotone on both sides, **3.3 times**
  the response per unit noise of the alternative (about four times over more
  repeats), and blind to nothing a hill climb needs.
* **The ``{110}`` ring power** is the cross-check and NOT a second metric to
  climb. It peaks in the same place (.4701 at focus) and then **aliases**: the
  ``{110}`` transfer crosses zero at ``1/(lambda g^2)`` = 5.978 nm, so the ring
  reads a minimum at +-6 nm (.0554 at -6, .0417 at +6) and a **secondary
  maximum** at +-8 nm (.2900 / .2804) where normalized variance is still
  falling (.0300 on both sides). A search that climbed this would settle a
  depth of focus away from focus and report a good number.

And one thing the vertex has to carry. The metric curve is **not a parabola**,
so a three-point fit answers with the step it was measured at: measured over
20 repeats (DESIGN section 3.19 table 2), the vertex sits at -0.1685 nm at a
+-2 nm step and -0.0933 nm at +-4 nm at 100 us, and -0.1776 / -0.0955 at
10 us, with 2 to 16 pm of scatter. The **73 to 82 pm** between them is not
noise and no error bar covers it -- though the DOSE dependence is: three
consecutive 20-repeat draws read 82.1 / 72.6 / 73.3 pm at 10 us and
75.2 / 76.4 / 75.5 at 100 us, so the two dwells are not resolved apart. ``FocusEstimate``
therefore carries ``step_m``, and an uneven triple gets ``nan`` rather than an
invented one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def ring_power(frame: np.ndarray, pixel_size_m: float, g_inv_m: float, width_inv_m: float) -> float:
    """Fraction of a frame's AC power inside ``|k| = g +- width`` (1/m).

    The frame's mean is removed first, so the answer is a fraction of what
    varies rather than of what is there -- dose-insensitive to first order,
    like the variance metric beside it. A frame with no AC power at all (a
    constant view, a blanked detector) reads 0.0 rather than dividing by zero.

    0.0 means "nothing varies at this frequency", so a band that the frame's
    own FFT grid cannot represent is REFUSED rather than answered with it: a
    20 nm field over 128 px puts Nyquist at 3.2e9 1/m, below the {110} g of
    6.33e9, and a cross-check that read 0.0 at every defocus there would look
    like a physics failure instead of the misconfiguration it is. Same
    convention as tests/test_twin_samples.py's "spectral band lies outside the
    FFT grid".
    """
    values = np.asarray(frame, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"a ring is measured on a two-dimensional frame, got {values.shape}")
    if not pixel_size_m > 0.0:
        raise ValueError(f"pixel_size_m must be positive, got {pixel_size_m}")
    if not width_inv_m > 0.0:
        raise ValueError(f"width_inv_m must be positive, got {width_inv_m}")
    if not g_inv_m > 0.0:
        raise ValueError(f"g_inv_m must be positive, got {g_inv_m}")
    ny, nx = values.shape
    ky = np.fft.fftfreq(ny, d=float(pixel_size_m))[:, None]
    kx = np.fft.fftfreq(nx, d=float(pixel_size_m))[None, :]
    radius = np.hypot(kx, ky)
    band = (radius >= g_inv_m - width_inv_m) & (radius <= g_inv_m + width_inv_m)
    if not band.any():
        raise ValueError(
            f"the band |k| = {g_inv_m} +- {width_inv_m} 1/m selects no pixel of this "
            f"frame's FFT grid, whose largest |k| is {float(radius.max())} 1/m at "
            f"{pixel_size_m} m per pixel -- a field of view or a g that do not go "
            "together, not a frame without contrast"
        )
    power = np.abs(np.fft.fft2(values - values.mean())) ** 2
    total = float(power.sum())
    if total <= 0.0:
        return 0.0
    return float(power[band].sum() / total)


@dataclass(frozen=True)
class FocusEstimate:
    """Where the metric peaks, how well that is known, and at what step.

    ``sigma_m`` is a PRECISION propagated from the metric's own scatter and
    says nothing about accuracy: measured on the twin (DESIGN section 3.19
    table 2) it is 2 to 16 pm while the vertex sits 93 to 178 pm from the
    twin's own ``C1 = 0``, and it moves 75 pm (100 us) to 82 pm (10 us) when
    ``step_m`` changes. Read the two together or not at all.

    ``curvature`` is always negative -- :func:`parabola_vertex` refuses a
    trough -- so its MAGNITUDE is the only information in it: how sharply the
    metric falls away from the peak, which is what makes a sigma small.
    """

    c1_m: float
    sigma_m: float
    step_m: float
    metric: str
    curvature: float
    probes: tuple[tuple[float, float], ...]


def _coefficients(probes: Sequence[tuple[float, float]]) -> tuple[float, float, np.ndarray]:
    """(a, b, denominator-scaled partials) of ``y = a x^2 + b x + c`` through three points."""
    if len(probes) != 3:
        raise ValueError(f"a three-point parabola takes exactly three probes, got {len(probes)}")
    (x1, y1), (x2, y2), (x3, y3) = ((float(x), float(y)) for x, y in probes)
    denominator = (x1 - x2) * (x1 - x3) * (x2 - x3)
    if denominator == 0.0:
        raise ValueError(f"a parabola needs three distinct defocus values, got {(x1, x2, x3)}")
    a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denominator
    b = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / denominator
    if a == 0.0:
        # ``+ 0.0`` collapses IEEE negative zero, which the closed form
        # produces about half the time and which reads as a sign in a message.
        raise ValueError(
            f"three collinear probes have no curvature ({a + 0.0:+.4e} per m^2) and so no vertex"
        )
    partials = np.array(
        [
            [(x2 - x3) / denominator, (x3 - x1) / denominator, (x1 - x2) / denominator],
            [
                (x3 * x3 - x2 * x2) / denominator,
                (x1 * x1 - x3 * x3) / denominator,
                (x2 * x2 - x1 * x1) / denominator,
            ],
        ]
    )
    return a, b, partials


def parabola_vertex(probes: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """``(vertex, curvature)`` of the parabola through three ``(x, metric)`` probes.

    Closed form, not a least-squares fit: three points determine a parabola
    exactly, so there is no residual and no error bar to be had from the fit
    itself -- :func:`vertex_sigma` propagates the metric's instead.

    **A NON-NEGATIVE curvature is refused by name.** Autofocus is the
    *maximum* of its metric (normalized variance peaks at
    focus), so the only parabola that has an answer here opens downward. Three
    probes that bracket a TROUGH still determine a perfectly good vertex --
    which is the metric's WORST point, returned with a tidy sigma beside it,
    precision without accuracy -- and a hill climb that started beyond the
    ring metric's own transfer zero is exactly how a caller gets one. The
    returned ``curvature`` is therefore always negative.
    """
    a, b, _ = _coefficients(probes)
    if a > 0.0:
        raise ValueError(
            f"autofocus seeks a MAXIMUM, so a vertex needs negative curvature; got "
            f"{a:+.4e} per m^2 -- these three probes bracket a trough, not a peak"
        )
    return -b / (2.0 * a), a


def vertex_sigma(probes: Sequence[tuple[float, float]], metric_sigma: float) -> float:
    """One sigma on the vertex, propagated from one sigma on the metric.

    ``a`` and ``b`` are linear in the three metric values, so
    ``d(vertex)/dy_i = -(1/2a) db/dy_i + (b/2a^2) da/dy_i`` exactly, and the
    sigma is their quadrature sum times ``metric_sigma``. First order, which
    is all three points support; checked against 20000 Monte Carlo draws at
    the twin's own operating point (``tests/test_focus_estimator.py``).
    """
    if metric_sigma < 0.0:
        raise ValueError(f"metric_sigma must be >= 0, got {metric_sigma}")
    a, b, partials = _coefficients(probes)
    gradient = -partials[1] / (2.0 * a) + (b / (2.0 * a * a)) * partials[0]
    return float(metric_sigma * math.sqrt(float(gradient @ gradient)))


def focus_estimate(
    probes: Sequence[tuple[float, float]],
    *,
    metric: str,
    metric_sigma: float,
    step_m: float | None = None,
) -> FocusEstimate:
    """A vertex, its propagated sigma, and the step it was measured at.

    ``step_m`` defaults to the probes' own spacing when they are evenly
    spaced and to ``nan`` when they are not -- an uneven triple HAS no step,
    and the whole reason this field exists is that a vertex without one
    cannot be compared with the next run's.

    Refuses a non-negative curvature by name, through :func:`parabola_vertex`:
    a triple that brackets a trough has no focus in it, and answering one with
    a ``c1_m`` and a small ``sigma_m`` would report the metric's worst point as
    its best. ``curvature`` on a returned estimate is therefore always < 0.
    """
    vertex, curvature = parabola_vertex(probes)
    if step_m is None:
        xs = sorted(float(x) for x, _ in probes)
        gaps = (xs[1] - xs[0], xs[2] - xs[1])
        step_m = gaps[0] if math.isclose(gaps[0], gaps[1], rel_tol=1e-9) else math.nan
    return FocusEstimate(
        c1_m=float(vertex),
        sigma_m=vertex_sigma(probes, metric_sigma),
        step_m=float(step_m),
        metric=str(metric),
        curvature=float(curvature),
        probes=tuple((float(x), float(y)) for x, y in probes),
    )


__all__ = [
    "FocusEstimate",
    "focus_estimate",
    "parabola_vertex",
    "ring_power",
    "vertex_sigma",
]
