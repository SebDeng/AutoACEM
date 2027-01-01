"""Partial coherence as one incoherent sum over probe states.

Three missing effects are ONE mechanism. A
finite source is a sum over probe POSITIONS; a chromatic spread a sum over
probe DEFOCUS; drift and vibration during an exposure a sum over positions in
TIME. All three are ``|psi|^2`` averaged over a set of probe coefficient
vectors through ONE projected potential, so this module carries them as one
object: a list of (position offset, defocus offset) samples and the weights
that integrate them. :func:`~autoacem_optics.wave.scan.diffraction_series`
does the summing, which is why the cost is N patterns and not N multislices.

This module is HOST-SIDE quadrature BOOKKEEPING only: it builds small numpy
node and weight arrays on the CPU and never touches a wave, a potential or an
``xp`` device array, which is why it is the one file in this package that takes
no ``xp`` handle. The arrays it hands out cross to the array module once, at
the call that consumes them.

Units follow the kernel's own split: positions in ANGSTROM, like
``probe_coefficients``' ``positions_a``; defocus in METRES, like
``Aberrations.c1_m``; angles in radians. Widths arrive as ARGUMENTS — the
source size and the defocus spread of a real column are config fields nobody
has measured yet, and nothing here may assume one.

**Why not a convolution.** In the IMAGE plane a source shift is a shift of the
scanned image, so the incoherent sum is exactly a convolution of the image —
which is what ``TwinNoiseConfig.source_fwhm_m`` already does on the raster path
(DESIGN section 3.14), and the two must never both be applied to one signal. In
the DIFFRACTION plane it is not: the pattern is not an image of the specimen,
and a probe shift changes the fringes inside the bright-field disc without
moving the disc. Measured on the 3 x 2 MoS2 fixture at C1 = +20 nm with a
1.5 A source, the two answers differ by 39.6 % of the pattern's peak, and the
{100} fringe amplitude reads 0.352 of coherent against the convolution's 0.200.
So the sum is over probe states, always.

**How many samples, and why it is refused rather than guessed.** Each axis has
a step it may not stride past. A position offset ``s`` enters a pattern as the
phase ``2 pi g.s`` of the lune where discs 0 and g overlap, and the largest
``g`` a pattern carries is ``2 alpha / lambda`` — so the step must resolve
``lambda / (4 alpha)``, the Nyquist pitch of incoherent imaging the renderer
already scans a supercell at. A defocus offset ``d`` enters as
``(pi d / lambda) omega^2``, whose largest excursion across the aperture is
``pi d alpha^2 / lambda`` — so the step must resolve ``lambda / alpha^2``, one
depth of focus (4.6397 nm at 80 kV and 30 mrad, against a 0.34798 A position
step). Sampling a Gaussian over +/- ``REACH_SIGMA`` sigmas at HALF of that step
puts the STEP deviation between the rule's own N and 2N+1 at 4.3e-4 or better
everywhere measured (table below), and Gauss-Hermite was tried and rejected for
it: its outer nodes sit at +/- 3.2 sigma with nothing between them, so on the
defocus axis at sigma = 20 nm it was still moving by 0.24 of peak between 31
and 63 nodes where a uniform grid had settled to 2e-4 by 33.

A quadrature this shape has TWO errors, and only one of them is the step. The
STEP error is what refining N buys down; the TRUNCATION error is the tail
beyond ``REACH_SIGMA`` that no N ever reaches, and it does NOT show up in an
N -> 2N+1 ladder, because every rung of such a ladder holds the reach fixed at
3 and the truncation cancels. Both are measured below, and truncation is the
LARGER of the two on six rows of seven.

Measured THROUGH the shipped ``diffraction_series``, so the sum this module
sizes is the sum the kernel performs. The fixture:
3 x 2 MoS2, 80 kV / 30 mrad, C1 = +20 nm, probe at the cell origin, grid
180 x 192 on the 9.480 x 10.947 A cell (band 244.1 mrad), the whole pattern
cropped at 100 mrad, deviation = max |I_a - I_b| / max I. STEP is the rule's
own N against 2N+1 at reach 3; TRUNCATION is reach 3 against reach 5 at an
IDENTICAL step, the reach-5 count being the smallest odd one that covers
+/- 5 sigma at the reach-3 grid's own spacing::

    axis     width        N -> 2N+1   step         reach 3 -> 5   truncation
    source   FWHM  0.5 A    9 ->  19   4.2570e-4    9 ->  15      2.7961e-4
    source   FWHM  1.0 A   17 ->  35   2.4870e-4   17 ->  29      5.2250e-4
    source   FWHM  2.0 A   31 ->  63   5.0333e-5   31 ->  51      1.7004e-4
    source   FWHM  3.0 A   45 ->  91   3.8471e-5   45 ->  75      1.9549e-4
    defocus  sigma 5 nm    15 ->  31   2.1799e-4   15 ->  25      3.6924e-4
    defocus  sigma 10 nm   27 ->  55   1.5018e-4   27 ->  45      3.9569e-4
    defocus  sigma 20 nm   53 -> 107   8.1790e-5   53 ->  89      6.1615e-4

So the honest budget is the sum. The worst single row is FWHM 1.0 A at
2.4870e-4 + 5.2250e-4 = 7.71e-4; adding the worst column to the worst column,
which no single configuration actually pays, gives 4.2570e-4 + 6.1615e-4 =
1.042e-3. A test on this quadrature asserts 2e-3: 4.70x the worst step row it
can see, and 1.92x the pessimistic step-plus-truncation total it cannot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NoReturn

import numpy as np

from ..aberrations import wavelength_m
from .units import wavelength_a

#: A Gaussian's full width at half maximum, in units of its sigma.
FWHM_PER_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))

#: How far either side of centre a Gaussian axis is sampled, in sigmas. Three
#: holds 0.9973 of the distribution, but 'the tail is only 0.27 %' is an
#: argument about weight and not about the pattern, so it was measured: at an
#: IDENTICAL step, going from reach 3 to reach 5 moves the pattern by 1.7e-4 to
#: 6.2e-4 (the table above), which is LARGER than the step error on six of the
#: seven rows and is the real floor of this quadrature. It is fixed at 3 rather
#: than raised because a reach of 5 costs (5/3)^2 = 2.8x the samples on the
#: source axis for a 6e-4 that the 2e-3 assertion already covers — and because
#: a truncation held FIXED is one a convergence ladder can be honest about,
#: while a truncation that varied with N would contaminate every rung.
REACH_SIGMA: float = 3.0

#: Samples per Nyquist step of the axis being integrated. Two, not one, because
#: the Nyquist step is the aliasing limit and not a converged one, and because
#: the thing a user reads off these patterns is far smaller than their peak:
#: the {100} shadow-image fringe is 1.25 % of the in-disc mean, so a
#: whole-pattern deviation of 4e-4 of peak is already a few percent of the
#: signal of interest. Measured 2026-09-05 at FWHM 1 A on the table above's
#: metric, one sample per step (N = 9) reads 3.6065e-4 against N = 19 and two
#: (N = 17) reads 2.4870e-4 against N = 35; the second sample buys the margin
#: on this metric and much more of one on the fringe it is read for.
STEPS_PER_NYQUIST: float = 2.0


@dataclass(frozen=True, eq=False)
class Spread:
    """A quadrature over probe states: (position, defocus) samples and weights.

    ``offsets_a`` are added to the probe position (angstrom) and
    ``defocus_offsets_m`` to ``Aberrations.c1_m`` (metres); ``weights`` sum to
    1, so the summed pattern is an average and total intensity is conserved by
    construction rather than by luck.
    """

    offsets_a: np.ndarray
    defocus_offsets_m: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        # Copy, never alias, like Crystal: COHERENT is a module singleton every
        # caller shares, and a Spread whose buffer stayed the caller's could be
        # mutated after the weights were checked to sum to 1.
        offsets = np.array(self.offsets_a, dtype=np.float64).reshape(-1, 2)
        defocus = np.array(self.defocus_offsets_m, dtype=np.float64).reshape(-1)
        weights = np.array(self.weights, dtype=np.float64).reshape(-1)
        if len(weights) == 0:
            raise ValueError("a Spread needs at least one sample")
        if not len(offsets) == len(defocus) == len(weights):
            raise ValueError(
                f"offsets, defocus offsets and weights must be the same length, got "
                f"{len(offsets)}, {len(defocus)} and {len(weights)}"
            )
        total = float(weights.sum())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"quadrature weights must sum to 1, got {total!r}")
        # Frozen means frozen: the exposed arrays refuse in-place writes too.
        offsets.flags.writeable = False
        defocus.flags.writeable = False
        weights.flags.writeable = False
        object.__setattr__(self, "offsets_a", offsets)
        object.__setattr__(self, "defocus_offsets_m", defocus)
        object.__setattr__(self, "weights", weights)

    @property
    def samples(self) -> int:
        return int(self.weights.size)

    @property
    def is_coherent(self) -> bool:
        """True when this spread is one unshifted, unaberrated sample.

        The one question every caller upstream asks, so the fully coherent
        path is a branch on a property and not on three separate zeros.
        """
        return (
            self.samples == 1
            and not bool(np.any(self.offsets_a))
            and not bool(np.any(self.defocus_offsets_m))
        )


#: One probe state: what every 'off' switch in this module returns, and what
#: ``diffraction_series`` defaults to.
COHERENT = Spread(np.zeros((1, 2)), np.zeros(1), np.ones(1))


def position_step_a(ht_v: float, aperture_rad: float) -> float:
    """The largest probe-position step a source quadrature may take, angstrom."""
    alpha = float(aperture_rad)
    if alpha <= 0.0:
        raise ValueError(f"aperture_rad must be positive, got {aperture_rad}")
    return wavelength_a(ht_v) / (4.0 * alpha)


def defocus_step_m(ht_v: float, aperture_rad: float) -> float:
    """The largest defocus step a chromatic quadrature may take, metres."""
    alpha = float(aperture_rad)
    if alpha <= 0.0:
        raise ValueError(f"aperture_rad must be positive, got {aperture_rad}")
    return wavelength_m(ht_v) / (alpha * alpha)


def _odd_points_for(span: float, step: float) -> int:
    """The odd node count that samples ``span`` at ``step / STEPS_PER_NYQUIST``."""
    count = math.ceil(span * STEPS_PER_NYQUIST / step) + 1
    return count + 1 - count % 2


def required_source_points(fwhm_a: float, ht_v: float, aperture_rad: float) -> int:
    """Nodes PER AXIS a source of this width needs; the sum costs its square."""
    sigma = float(fwhm_a) / FWHM_PER_SIGMA
    return _odd_points_for(2.0 * REACH_SIGMA * sigma, position_step_a(ht_v, aperture_rad))


def required_defocus_points(sigma_m: float, ht_v: float, aperture_rad: float) -> int:
    """Nodes a chromatic defocus distribution of this sigma needs."""
    return _odd_points_for(2.0 * REACH_SIGMA * float(sigma_m), defocus_step_m(ht_v, aperture_rad))


def required_smear_points(path_a: tuple[float, float], ht_v: float, aperture_rad: float) -> int:
    """Nodes a straight drift path needs, rounded up to odd like the other two.

    A top hat has no centre node to protect, so the odd rounding buys nothing
    here except one rule for all three counters and at most one extra node —
    which is cheaper than a caller having to remember which counter is which.
    """
    length = math.hypot(float(path_a[0]), float(path_a[1]))
    if not math.isfinite(length):
        raise ValueError(f"a drift path must be finite, got {path_a!r}")
    if length <= 0.0:
        return 1
    count = max(2, math.ceil(length * STEPS_PER_NYQUIST / position_step_a(ht_v, aperture_rad)))
    return count + 1 - count % 2


def _positive_width(value: float, name: str, unit: str) -> float:
    """A width is zero (meaning coherent) or positive and finite; nothing else.

    Zero is a real answer and returns :data:`COHERENT`, so a negative or NaN
    width must not fall through the same ``<= 0.0`` branch and be silently
    granted it — that would turn a caller's sign error into a quiet no-op.
    """
    width = float(value)
    if not math.isfinite(width) or width < 0.0:
        raise ValueError(
            f"{name} must be zero or a positive finite length in {unit}, got {value!r}"
        )
    return width


def _gaussian_nodes(sigma: float, points: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniform nodes over +/- REACH_SIGMA sigma, with normalised Gaussian weights."""
    nodes = np.linspace(-REACH_SIGMA * sigma, REACH_SIGMA * sigma, points)
    weights = np.exp(-0.5 * (nodes / sigma) ** 2)
    return nodes, weights / weights.sum()


def _refuse_short(kind: str, needed: int, points: int, step: float, unit: str) -> NoReturn:
    """Refuse a quadrature, saying which of the two rules it broke.

    Two different mistakes with two different fixes: too few nodes is answered
    by raising the count, a merely even one only by making it odd — telling a
    caller who already passed 100 points to 'raise illumination.points' would
    send them the wrong way. Short wins the tie, because a count that is both
    short and even has to grow before its parity matters.
    """
    if points < needed:
        raise ValueError(
            f"a {kind} needs at least {needed} ODD quadrature points to sample +/-"
            f"{REACH_SIGMA:.0f} sigma at half its {step:.4g} {unit} Nyquist step, got "
            f"points={points}; raise illumination.points (or narrow the width)"
        )
    raise ValueError(
        f"a {kind} has enough quadrature points but they must be ODD, so the coherent "
        f"centre sample exists, got points={points}; use {points + 1} or {points - 1} — "
        f"do not raise illumination.points, {points} is already past the {needed} needed"
    )


def gaussian_source(fwhm_a: float, points: int, *, ht_v: float, aperture_rad: float) -> Spread:
    """An incoherent source of this FWHM, as ``points`` squared probe positions.

    ``points <= 1`` is the OFF switch and returns :data:`COHERENT` whatever the
    (valid) width — a negative or non-finite one is refused before the count is
    looked at — because one probe state is a coherent probe and a caller asking
    for one sample is asking not to pay for a sum; ``2 <= points < needed`` is a
    caller who meant to pay and underpaid, and is refused. The same split holds
    in the other two builders.
    """
    fwhm = _positive_width(fwhm_a, "a source FWHM", "angstrom")
    count = int(points)
    if fwhm == 0.0 or count <= 1:
        return COHERENT
    needed = required_source_points(fwhm, ht_v, aperture_rad)
    if count < needed or count % 2 == 0:
        _refuse_short(
            f"{fwhm:.4g} A source", needed, count, position_step_a(ht_v, aperture_rad), "A"
        )
    nodes, weights = _gaussian_nodes(fwhm / FWHM_PER_SIGMA, count)
    gx, gy = np.meshgrid(nodes, nodes, indexing="xy")
    wx, wy = np.meshgrid(weights, weights, indexing="xy")
    return Spread(
        offsets_a=np.stack([gx.ravel(), gy.ravel()], axis=-1),
        defocus_offsets_m=np.zeros(count * count),
        weights=(wx * wy).ravel(),
    )


def defocus_spread(sigma_m: float, points: int, *, ht_v: float, aperture_rad: float) -> Spread:
    """A chromatic defocus distribution of one sigma, as ``points`` probe defocus values."""
    sigma = _positive_width(sigma_m, "a defocus spread sigma", "metres")
    count = int(points)
    if sigma == 0.0 or count <= 1:
        return COHERENT
    needed = required_defocus_points(sigma, ht_v, aperture_rad)
    if count < needed or count % 2 == 0:
        _refuse_short(
            f"{sigma * 1e9:.4g} nm defocus spread",
            needed,
            count,
            defocus_step_m(ht_v, aperture_rad) * 1e9,
            "nm",
        )
    nodes, weights = _gaussian_nodes(sigma, count)
    return Spread(np.zeros((count, 2)), nodes, weights)


def path_smear(
    path_a: tuple[float, float], points: int, *, ht_v: float, aperture_rad: float
) -> Spread:
    """The probe walking a straight path during one exposure: the midpoint rule.

    ``path_a`` is the probe's TOTAL displacement over the exposure, in the same
    frame as ``positions_a``. The nodes are the midpoints of ``points`` equal
    intervals, so the pattern's effective moment is the middle of the exposure
    rather than its start — which is more correct than what a stationary sample
    at t0 gives, and different from it at any nonzero drift.

    A path may point anywhere, so its components are signed; only its LENGTH is
    a width, and it is that length which must be finite. Unlike the two
    Gaussians this one accepts an even count above ``required_smear_points``: a
    top hat has no centre node to protect.
    """
    px, py = float(path_a[0]), float(path_a[1])
    if not (math.isfinite(px) and math.isfinite(py)):
        raise ValueError(f"a drift path must be finite, got {path_a!r}")
    count = int(points)
    if (px == 0.0 and py == 0.0) or count <= 1:
        return COHERENT
    needed = required_smear_points((px, py), ht_v, aperture_rad)
    if count < needed:
        raise ValueError(
            f"a {math.hypot(px, py):.4g} A drift path during one exposure needs at least "
            f"{needed} quadrature points to sample it at half the "
            f"{position_step_a(ht_v, aperture_rad):.4g} A Nyquist step, got points={count}; "
            f"raise illumination.points, shorten the exposure, or slow the drift"
        )
    fractions = (np.arange(count) + 0.5) / count
    return Spread(
        offsets_a=np.stack([fractions * px, fractions * py], axis=-1),
        defocus_offsets_m=np.zeros(count),
        weights=np.full(count, 1.0 / count),
    )


def combine(*spreads: Spread) -> Spread:
    """The tensor product of independent axes: offsets add, weights multiply."""
    parts = [spread for spread in spreads if not spread.is_coherent]
    if not parts:
        return COHERENT
    if len(parts) == 1:
        return parts[0]
    offsets = np.zeros((1, 2))
    defocus = np.zeros(1)
    weights = np.ones(1)
    for part in parts:
        offsets = (offsets[:, None, :] + part.offsets_a[None, :, :]).reshape(-1, 2)
        defocus = (defocus[:, None] + part.defocus_offsets_m[None, :]).reshape(-1)
        weights = (weights[:, None] * part.weights[None, :]).reshape(-1)
    return Spread(offsets, defocus, weights)


__all__ = [
    "COHERENT",
    "FWHM_PER_SIGMA",
    "REACH_SIGMA",
    "STEPS_PER_NYQUIST",
    "Spread",
    "combine",
    "defocus_spread",
    "defocus_step_m",
    "gaussian_source",
    "path_smear",
    "position_step_a",
    "required_defocus_points",
    "required_smear_points",
    "required_source_points",
]
