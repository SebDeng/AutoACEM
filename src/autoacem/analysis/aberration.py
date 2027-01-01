"""Aberrations from the interference in overlapping CBED discs.

Pure numpy, no instrument knowledge, no side effects, and **no idea what is on
the stage**: what this module knows about the sample arrives as a
:class:`DiscGeometry`, exactly as ``analysis/dpc.py``'s estimators take a
``DetectorGeometry``. :func:`hexagonal_orders` is geometry and not sample
knowledge — the caller passes a lattice constant and an azimuth and gets
vectors back.

The physics, stated once
------------------------
A probe of semi-angle ``alpha`` illuminates a thin crystal. In the diffraction
plane the incident wave is ``A(w) exp(-i chi(w))`` over the aperture ``A``, and
a periodic specimen convolves it with its own reciprocal lattice: the exit wave
is ``sum_g c_g A(w - lambda g) exp(-i chi(w - lambda g))``. Two discs overlap
where both apertures cover ``w``, and there the intensity carries their
interference. On a **monolayer** the diffracted amplitudes are small — measured
on the twin's MoS2, the discs outside the direct one carry 0.8 % of its
intensity (``tests/test_aberration_twin.py``) — so to first order in that
amplitude::

    I(w) = |c_0|^2 + sum_g M_g(w) * [ n_g + b_g cos(dchi_g(w) + phi_g) ]
    dchi_g(w) = chi(w) - chi(w - lambda g)

with ``M_g`` the lune of order ``g``, ``n_g`` that order's own share of the
intensity and ``phi_g`` a constant absorbing the structure-factor phase **and
the probe's position on the cell** (a probe shift is a phase linear in ``w``,
whose difference across a lune is a constant). The order-to-order cross terms
are second order in the same small amplitude and are not modelled; that
approximation is what the ``C1`` bias is made of — the envelope DESIGN §3.19
records, measured by ``scripts/measure_aberration_envelope.py``.

Two consequences worth having in front of you, both asserted in
``tests/test_aberration_geometry.py``:

* ``C1`` and ``A1`` are **quadratic** in ``w``, and a quadratic form's
  difference ``Q(w) - Q(w - wg)`` is **linear** in ``w``. Each lune's fringe is
  therefore a plane wave whose wavevector is ``(2 pi / lambda) M wg`` for
  ``M = [[C1 + A1x, A1y], [A1y, C1 - A1x]]``. Twelve to eighteen such
  wavevectors determine three numbers, comfortably.
* ``B2`` and ``A2`` are **cubic**, so their difference keeps a term quadratic
  in ``w`` that changes sign with ``g`` — the fringes curve, and they curve the
  other way in the ``-g`` lune. Comparing the ``+g`` and ``-g`` lunes isolates
  them, and it is why the odd terms are recoverable at all.

And the limit, stated in the same breath: at ``C1 = 0`` with no other
aberration ``dchi_g`` is identically zero, the ``cos`` column becomes the
lune's own indicator, and one pattern carries nothing. :func:`fit_aberrations`
therefore takes a **series at known applied defocus offsets**, not a pattern.

The estimator
-------------
For a FIXED ``(C1, A1, B2, A2)`` the model above is **linear** in its nuisance
parameters -- two background columns per pattern, plus ``(n_g, p_g, q_g)`` per
lune with ``b_g cos(dchi + phi_g) = p_g cos(dchi) + q_g sin(dchi)``. So they are
eliminated in closed form by one least-squares solve per pattern and only the
seven (or eight) real aberration numbers are ever searched. That is variable
projection, and it is what lets this be numpy and twenty lines rather than an
optimiser dependency. The outer loop is Levenberg-Marquardt on a numerical
Jacobian of the **profiled** residual, which is the Golub-Pereyra derivative:
differencing the profiled residual re-solves the linear part, so the nuisances'
response to a step in chi is already in it.

``C1`` is gridded before the loop starts, because the profiled cost in ``C1``
is periodic-ish on the scale of one fringe per lune and Levenberg-Marquardt
from zero lands in whichever trough it started in (measured, DESIGN 3.19).
**And the grid is read as evidence, not just used as a starting point**: a
minimum sitting on one of its endpoints means the cost was still falling where
the search ran out, so the truth is outside ``+-c1_search_m`` and
:func:`fit_aberrations` refuses by name. Started from the edge anyway it
answers a plausible number with a picometre error bar — measured, +12 nm of
defocus came back as -5.3 nm at 156 of its own sigma — which is the one failure
in this module that looks exactly like a good measurement from outside.

The sigma is ``s^2 (J^T J)^-1`` with ``s^2`` the residual mean square, which
assumes homoscedastic residuals; shot noise on a nearly uniform disc is
approximately that. It is a PRECISION and on the twin it is an order of
magnitude smaller than the accuracy (DESIGN 3.19 table 4). Read the two
together or not at all.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..physics.aberrations import CONTROL_NAMES, Aberrations, chi, wavelength_m


@dataclass(frozen=True)
class DiscGeometry:
    """Where the discs are on a camera, and how far they reach.

    ``angular_pixel_rad`` is ``(dy, dx)`` — a frame's own
    ``extra["angular_pixel_rad"]`` — and ``shape`` its ``(ny, nx)``; together
    they place the optic axis at ``((ny - 1) / 2, (nx - 1) / 2)``, which is
    where ``detectors.Pixelated.resample`` puts it and NOT where an fftshift
    would.

    ``orders_inv_m`` are spatial frequencies (1/m), so the scattering angle of
    order ``g`` is ``wavelength_m * g``. ``order_labels`` are the Miller indices
    that name them, one per order, and they are **required**: they are the keys
    of everything this class returns, so a geometry that made them up would hand
    a caller a `(h, k)` that names no reflection. :func:`hexagonal_orders`
    returns the two together for exactly this reason.

    ``edge_margin_rad`` trims every disc, and it is not cosmetic: the camera
    resamples the pattern onto its own grid, so the aperture edge is a
    ramp a pixel or two wide rather than a step, and a fit that includes it
    fits the ramp. Measured: an 8-pixel margin beats a 3-pixel one on the odd
    terms and no margin at all comes back 10 nm out on ``B2.x`` (DESIGN §3.19
    table 8b).
    """

    aperture_rad: float
    ht_v: float
    angular_pixel_rad: tuple[float, float]
    shape: tuple[int, int]
    orders_inv_m: tuple[tuple[float, float], ...]
    order_labels: tuple[tuple[int, int], ...]
    edge_margin_rad: float = 0.0

    def __post_init__(self) -> None:
        if not self.aperture_rad > 0.0:
            raise ValueError(f"aperture_rad must be positive, got {self.aperture_rad}")
        if not self.ht_v > 0.0:
            raise ValueError(f"ht_v must be positive, got {self.ht_v}")
        if not all(pixel > 0.0 for pixel in self.angular_pixel_rad):
            raise ValueError(
                f"an angular pixel must be positive on both axes, got {self.angular_pixel_rad}"
            )
        if not all(int(n) > 1 for n in self.shape):
            raise ValueError(f"a camera's pixel shape must be at least 2x2, got {self.shape}")
        if not 0.0 <= self.edge_margin_rad < self.aperture_rad:
            raise ValueError(
                f"edge_margin_rad must be in [0, aperture_rad), got "
                f"{self.edge_margin_rad} against {self.aperture_rad}"
            )
        if len(self.order_labels) != len(self.orders_inv_m):
            raise ValueError(
                f"one label per order: {len(self.order_labels)} labels for "
                f"{len(self.orders_inv_m)} orders"
            )
        # A frame that does not reach the aperture makes `direct_mask` the whole
        # frame, and every areal number computed from it a lie about a circle
        # nobody imaged. The half-extent is the shorter of the two half-axes,
        # because a disc has to fit both.
        # ``(n - 1) * d / 2`` and not ``n * d / 2``: the grid `angles` builds runs
        # from ``-(n - 1) d / 2`` to ``+(n - 1) d / 2``, so the last pixel CENTRE
        # is half a pixel inside what the frame's extent would suggest.
        half_extent = 0.5 * min(
            (int(self.shape[0]) - 1) * self.angular_pixel_rad[0],
            (int(self.shape[1]) - 1) * self.angular_pixel_rad[1],
        )
        if half_extent < self.aperture_rad:
            raise ValueError(
                f"a {self.shape[0]}x{self.shape[1]} frame at "
                f"{self.angular_pixel_rad} rad per pixel reaches "
                f"{1e3 * half_extent:.3f} mrad and does not hold the direct disc at "
                f"aperture_rad = {1e3 * self.aperture_rad:.3f} mrad"
            )
        # And an order whose disc misses the direct one has no lune at all. Left
        # in, it is a silently empty mask here and an all-zero pair of design
        # columns in the fit — a rank-deficient solve reported as a measurement.
        # Measured against ``2 * inner_radius_rad`` and NOT ``2 * aperture_rad``,
        # because `masks_at` cuts every disc at the inner radius: an order at
        # 55.0 mrad against a 30 mrad aperture overlaps on paper and has an
        # empty lune once a 20-pixel margin has trimmed both discs to 26.1.
        lam = wavelength_m(self.ht_v)
        overlap_limit = 2.0 * self.inner_radius_rad
        for label, (gx, gy) in zip(self.order_labels, self.orders_inv_m):
            angle = lam * math.hypot(float(gx), float(gy))
            if angle >= overlap_limit:
                raise ValueError(
                    f"order {label} sits at {1e3 * angle:.3f} mrad, at or past the "
                    f"{1e3 * overlap_limit:.3f} mrad two discs trimmed to "
                    f"inner_radius_rad = {1e3 * self.inner_radius_rad:.3f} mrad stop "
                    f"overlapping at: it has no lune"
                )

    @property
    def wavelength_m(self) -> float:
        """The electron wavelength at ``ht_v``, metres."""
        return wavelength_m(self.ht_v)

    @property
    def inner_radius_rad(self) -> float:
        """The aperture the masks are actually cut at, after the edge margin."""
        return float(self.aperture_rad - self.edge_margin_rad)

    def angles(self) -> tuple[np.ndarray, np.ndarray]:
        """``(wx, wy)`` scattering angles of every pixel, radians, ``(ny, nx)`` each."""
        ny, nx = int(self.shape[0]), int(self.shape[1])
        dy, dx = self.angular_pixel_rad
        wy = ((np.arange(ny) - (ny - 1) / 2.0) * dy)[:, None]
        wx = ((np.arange(nx) - (nx - 1) / 2.0) * dx)[None, :]
        return np.broadcast_to(wx, (ny, nx)).copy(), np.broadcast_to(wy, (ny, nx)).copy()

    def order_angles_rad(self) -> tuple[tuple[float, float], ...]:
        """Each order's disc centre as a scattering angle, ``lambda * g``."""
        lam = self.wavelength_m
        return tuple((lam * gx, lam * gy) for gx, gy in self.orders_inv_m)

    def direct_mask(self) -> np.ndarray:
        """Pixels inside the direct disc, trimmed by ``edge_margin_rad``."""
        wx, wy = self.angles()
        return (wx * wx + wy * wy) <= self.inner_radius_rad**2

    def masks_at(
        self, wx: np.ndarray, wy: np.ndarray
    ) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
        """``(direct, {label: lune})`` on angle grids the caller already has.

        The one place a mask is cut, so :meth:`direct_mask`, :meth:`lune_masks`,
        :meth:`overlap_fraction` and :func:`overlap_phase` cannot drift apart —
        and so each of them builds :meth:`angles` **once** rather than once per
        mask it needs (two 8 MB float64 grids at 1024^2, three times over).
        """
        radius2 = self.inner_radius_rad**2
        direct = (wx * wx + wy * wy) <= radius2
        lunes: dict[tuple[int, int], np.ndarray] = {}
        for label, (tx, ty) in zip(self.order_labels, self.order_angles_rad()):
            lunes[label] = direct & (((wx - tx) ** 2 + (wy - ty) ** 2) <= radius2)
        return direct, lunes

    def lune_masks(self) -> dict[tuple[int, int], np.ndarray]:
        """Per order, the pixels where its disc overlaps the direct one."""
        return self.masks_at(*self.angles())[1]

    def overlap_fraction(self) -> float:
        """Mean share of the direct disc one order's lune covers.

        A single number for "how much of this pattern is actually carrying
        chi differences", which is what a caller wants on a result rather
        than eighteen areas.
        """
        direct_mask, masks = self.masks_at(*self.angles())
        direct = float(direct_mask.sum())
        if direct <= 0.0 or not masks:
            return 0.0
        return float(np.mean([float(mask.sum()) / direct for mask in masks.values()]))


def hexagonal_orders(
    a_m: float,
    *,
    azimuth_rad: float,
    ht_v: float,
    aperture_rad: float,
    shells: int = 3,
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[int, int], ...]]:
    """The g vectors of a hexagonal lattice whose discs overlap the direct one.

    Reciprocal basis of the ``a x a*sqrt(3)`` cell the twin builds
    (``autoacem_optics/wave/structure.py``): ``b1`` at ``azimuth - 30`` degrees and
    ``b2`` at ``azimuth + 90``, both of length ``2 / (a sqrt(3))``. An order
    ``(h, k)`` is ``h b1 + k b2`` and its shell is ``h^2 - hk + k^2``, so the
    first three shells are ``{100}`` (6 orders), ``{110}`` (6) and ``{200}``
    (6) — at 80 kV / 30 mrad, 15.26, 26.43 and 30.51 mrad.

    Two discs of radius ``alpha`` overlap while their centres are closer than
    ``2 alpha``, so that rule caps the set whatever ``shells`` asks for: at
    30 mrad it admits seven shells and 54 orders, and three of them ship
    because seven cost three times the fit time for no gain in accuracy the
    measurement could see (DESIGN §3.19 table 8).

    This function knows a lattice constant and an azimuth, both of which the
    caller measured or configured. It does not know what the sample IS, and it
    must not: the recipe is where the sample lives.
    """
    if not a_m > 0.0:
        raise ValueError(f"a lattice constant must be positive, got {a_m}")
    if not aperture_rad > 0.0:
        raise ValueError(f"aperture_rad must be positive, got {aperture_rad}")
    if int(shells) < 1:
        raise ValueError(f"shells must be >= 1, got {shells}")
    g1 = 2.0 / (math.sqrt(3.0) * float(a_m))
    b1 = (
        g1 * math.cos(azimuth_rad - math.pi / 6.0),
        g1 * math.sin(azimuth_rad - math.pi / 6.0),
    )
    b2 = (
        g1 * math.cos(azimuth_rad + math.pi / 2.0),
        g1 * math.sin(azimuth_rad + math.pi / 2.0),
    )
    lam = wavelength_m(ht_v)
    reach = 2.0 * float(aperture_rad)
    candidates: list[tuple[int, tuple[int, int], tuple[float, float]]] = []
    # An order reaches the direct disc only while lam*g1*sqrt(h^2 - hk + k^2)
    # < reach, and on a hexagonal basis sqrt(h^2 - hk + k^2) >= (sqrt3 / 2) *
    # max(|h|, |k|) — an equality, attained at k = 2h, so this is the true
    # packing factor and not a slack estimate. Writing r = reach / (lam g1),
    # every kept index therefore satisfies max(|h|, |k|) < 2r / sqrt3, and
    # ceil of that is a bound the search cannot cross.
    #
    # Derived and not fixed, because a fixed one truncates SILENTLY, which is
    # the docstring's "whatever `shells` asks for" quietly becoming false: a
    # hard +-8 loses orders from 60 mrad and from a 10 A cell, and r + 1 —
    # which forgets the sqrt3/2 — is right at MoS2 (r = 3.9) but keeps 788 of
    # 804 orders at 12 A and 2128 of 2244 at 20 A.
    bound = math.ceil(2.0 * reach / (math.sqrt(3.0) * lam * g1))
    for h in range(-bound, bound + 1):
        for k in range(-bound, bound + 1):
            if h == 0 and k == 0:
                continue
            g = (h * b1[0] + k * b2[0], h * b1[1] + k * b2[1])
            if lam * math.hypot(*g) >= reach:
                continue
            candidates.append((h * h - h * k + k * k, (h, k), g))
    kept_shells = sorted({shell for shell, _, _ in candidates})[: int(shells)]
    chosen = [(label, g) for shell, label, g in candidates if shell in kept_shells]
    chosen.sort(key=lambda item: (item[0][0], item[0][1]))
    return tuple(g for _label, g in chosen), tuple(label for label, _g in chosen)


def _chi_difference(
    wx: np.ndarray,
    wy: np.ndarray,
    order_angle_rad: tuple[float, float],
    aberrations: Aberrations,
    wavelength: float,
) -> np.ndarray:
    """``chi(w) - chi(w - wg)`` at the given angles. The one place this is computed."""
    tx, ty = order_angle_rad
    return chi(wx, wy, aberrations, wavelength) - chi(wx - tx, wy - ty, aberrations, wavelength)


def overlap_phase(
    geometry: DiscGeometry, aberrations: Aberrations
) -> dict[tuple[int, int], np.ndarray]:
    """``chi(w) - chi(w - lambda g)`` per order, ``nan`` outside that order's lune.

    The model side of the estimator, in the shape a human reads: one full-frame
    array per order, finite exactly where the two discs overlap. The fit uses
    the same :func:`_chi_difference` on a flat selection of in-disc pixels, so
    there is one implementation of the physics and two ways in.

    ``nan`` and not zero outside the lune, because zero is a legal *value* of
    the phase — it is what every order reads at zero aberration — and a caller
    who cannot tell "no overlap" from "no phase difference" will average the
    two together.
    """
    wx, wy = geometry.angles()
    lam = geometry.wavelength_m
    _direct, masks = geometry.masks_at(wx, wy)
    out: dict[tuple[int, int], np.ndarray] = {}
    for label, angle in zip(geometry.order_labels, geometry.order_angles_rad()):
        values = _chi_difference(wx, wy, angle, aberrations, lam)
        out[label] = np.where(masks[label], values, np.nan)
    return out


#: The nonlinear parameter vector, in order. The first seven are exactly
#: ``physics.aberrations.CONTROL_NAMES``; ``C3`` rides along behind them
#: because it is a twin/column state and not a control.
_PARAMETERS: tuple[str, ...] = (*CONTROL_NAMES, "C3")

#: Which parameter slots each nameable group owns.
_GROUPS: dict[str, tuple[int, ...]] = {
    "C1": (0,),
    "A1": (1, 2),
    "B2": (3, 4),
    "A2": (5, 6),
}

#: Finite-difference step per parameter, metres, one natural unit each:
#: 1 pm for the first-order terms, 0.1 nm for the odd ones, 10 nm for C3.
#: Small enough to be linear, large enough that the least-squares solve's own
#: round-off does not dominate the difference.
_FD_STEP: tuple[float, ...] = (1e-12, 1e-12, 1e-12, 1e-10, 1e-10, 1e-10, 1e-10, 1e-8)


@dataclass(frozen=True)
class AberrationFit:
    """What one defocus series says about the low-order aberrations.

    ``aberrations`` and ``sigma`` are **in the pattern's own frame**, which is
    the camera's and not the corrector's: the fit reads the orders where the
    camera puts them, so its ``A1``, ``B2`` and ``A2`` azimuths are the
    camera's too. ``frame_rotation_rad`` is 0.0 to say "unrotated"; turning the
    answer into the corrector's frame is one call to
    ``physics.aberrations.rotate_aberrations`` and one angle **that has to be
    measured on each column**. ``C1`` is round and does not move, which is why
    an autofocus never had to care.

    ``sigma`` carries one entry per FREE control and none at all for a held
    one — an absent key, never a zero or a NaN standing in for an error bar.

    ``c3_m`` is a labelled radial residual and is **not promised**: measured
    at 100 ms with zero C3 on the twin's column the fit returns 0.8 to 1.5 um
    with a 0.15 to 0.19 um sigma — five to eight sigma from a truth of zero.
    Report it, never act on it.

    ``residual`` is ``1 - R^2``: the share of the patterns' own variance the
    model does not explain. On the twin at 10 ms it is ~0.75 and at 100 ms
    ~0.29, which is shot noise; a value near 1.0 means the fit explained
    nothing.

    ``converged`` says whether Levenberg-Marquardt STOPPED or merely RAN OUT.
    The two are not the same answer wearing different labels: a loop that
    exhausted ``max_iterations`` reports wherever it was standing when the
    budget ended, with a sigma computed from that same half-finished Jacobian
    — a well-formed error bar around a number still moving. It is not a
    hypothetical: measured over 27 runs through
    ``recipes.measure_aberrations``, the loop takes 8 to 61 iterations, so the
    60 this shipped with ran out on about one of them. A caller that acts on
    the number acts on ``converged`` first. It defaults to **False**: a flag
    whose whole purpose is to be believed must be loud when somebody forgets
    to set it, not quietly optimistic.
    """

    aberrations: Aberrations
    sigma: Mapping[str, float]
    c3_m: float | None
    c3_sigma_m: float | None
    residual: float
    orders_used: int
    overlap_fraction: float
    iterations: int
    patterns: int
    converged: bool = False
    frame_rotation_rad: float = 0.0


class _Design:
    """The in-disc pixels, their angles, and the per-lune membership flags.

    Built once per fit and reused by every residual evaluation, because the
    masks do not depend on the aberrations and rebuilding eighteen 1024²
    boolean arrays per Levenberg-Marquardt step is the whole cost.
    """

    def __init__(self, geometry: DiscGeometry, *, stride: int = 2) -> None:
        if int(stride) < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        wx, wy = geometry.angles()
        # One `masks_at` and not `direct_mask()` + `lune_masks()`, which would
        # build the two 8 MB angle grids twice more.
        direct, masks = geometry.masks_at(wx, wy)
        if stride > 1:
            keep = np.zeros_like(direct)
            keep[::stride, ::stride] = True
            direct = direct & keep
        self.index = np.flatnonzero(direct.ravel())
        needed = 2 + 3 * len(geometry.orders_inv_m)
        if self.index.size <= needed:
            raise ValueError(
                f"{self.index.size} pixels inside the direct disc is not more than the "
                f"{needed} nuisance parameters this geometry needs; use a smaller "
                f"stride, a smaller edge margin, or a camera with more pixels"
            )
        self.wx = wx.ravel()[self.index]
        self.wy = wy.ravel()[self.index]
        self.lunes = [masks[label].ravel()[self.index] for label in geometry.order_labels]
        self.order_angles = geometry.order_angles_rad()
        self.wavelength_m = geometry.wavelength_m
        self.aperture_rad = geometry.aperture_rad
        self.overlap_fraction = float(
            np.mean([float(lune.mean()) for lune in self.lunes]) if self.lunes else 0.0
        )

    @property
    def columns(self) -> int:
        return 2 + 3 * len(self.lunes)

    def matrix(self, aberrations: Aberrations) -> np.ndarray:
        """The design matrix at these aberrations: ``(pixels, 2 + 3 * orders)``."""
        radial = (self.wx**2 + self.wy**2) / (self.aperture_rad**2)
        out = np.empty((self.index.size, self.columns), dtype=np.float64)
        out[:, 0] = 1.0
        out[:, 1] = radial
        for position, (angle, lune) in enumerate(zip(self.order_angles, self.lunes)):
            phase = _chi_difference(self.wx, self.wy, angle, aberrations, self.wavelength_m)
            column = 2 + 3 * position
            out[:, column] = lune
            out[:, column + 1] = np.where(lune, np.cos(phase), 0.0)
            out[:, column + 2] = np.where(lune, np.sin(phase), 0.0)
        return out


def _aberrations_from(theta: np.ndarray) -> Aberrations:
    return Aberrations(
        c1_m=float(theta[0]),
        a1_m=complex(theta[1], theta[2]),
        b2_m=complex(theta[3], theta[4]),
        a2_m=complex(theta[5], theta[6]),
        c3_m=float(theta[7]),
    )


def _profiled_residual(
    theta: np.ndarray,
    design: _Design,
    patterns: Sequence[np.ndarray],
    offsets: Sequence[float],
) -> np.ndarray:
    """The residual with every linear nuisance eliminated, all patterns concatenated."""
    blocks: list[np.ndarray] = []
    for values, offset in zip(patterns, offsets):
        local = theta.copy()
        local[0] = local[0] + float(offset)
        matrix = design.matrix(_aberrations_from(local))
        coefficients, *_ = np.linalg.lstsq(matrix, values, rcond=None)
        blocks.append(values - matrix @ coefficients)
    return np.concatenate(blocks)


def _profiled_cost(
    theta: np.ndarray,
    design: _Design,
    patterns: Sequence[np.ndarray],
    offsets: Sequence[float],
) -> float:
    residual = _profiled_residual(theta, design, patterns, offsets)
    return float(residual @ residual)


def _jacobian(
    theta: np.ndarray,
    residual: np.ndarray,
    free: np.ndarray,
    design: _Design,
    patterns: Sequence[np.ndarray],
    offsets: Sequence[float],
) -> np.ndarray:
    out = np.empty((residual.size, int(free.size)))
    for position, slot in enumerate(free):
        step = _FD_STEP[slot]
        moved = theta.copy()
        moved[slot] += step
        out[:, position] = (_profiled_residual(moved, design, patterns, offsets) - residual) / step
    return out


def fit_aberrations(
    patterns: Sequence[np.ndarray],
    geometry: DiscGeometry,
    *,
    defocus_offsets_m: Sequence[float],
    fit: Sequence[str] = ("C1", "A1", "B2", "A2"),
    c1_guess_m: float = 0.0,
    c1_search_m: float = 4e-9,
    c1_step_m: float = 0.5e-9,
    radial_c3: bool = False,
    stride: int = 2,
    max_iterations: int = 300,
) -> AberrationFit:
    """Fit chi to the interference in the disc overlaps of a defocus series.

    ``patterns`` are camera frames of ``geometry.shape``; ``defocus_offsets_m``
    is the defocus that was **applied** for each, and the fitted ``C1`` is the
    residual at the offset-zero point.

    **A series, not a pattern**, and the refusal is not defensive programming.
    With one free phase per lune the model is invariant under ``chi -> -chi``,
    so a single pattern cannot tell ``+C1`` from ``-C1`` — measured, the two
    costs agree bit-for-bit (``tests/test_aberration_fit.py``). And below about
    one fringe per lune the nuisances fit any smooth field, which near the
    optimum is every pattern. Two patterns at two different defocus values fix
    both.

    ``fit`` names the groups that are free; anything not named is held at zero
    and gets no entry in ``sigma``. ``radial_c3`` adds ``C3`` as an eighth
    nonlinear parameter, reported in ``c3_m``/``c3_sigma_m`` and **never**
    promised.

    ``c1_search_m`` and ``c1_step_m`` are the coarse ``C1`` grid, and the grid
    is **evidence and not just a starting point**: when its minimum lands on an
    endpoint the cost was still falling where the search ran out, the truth is
    outside the window, and this function **refuses by name** rather than
    starting Levenberg-Marquardt from the edge. Measured (DESIGN §3.19
    table 4c, the pre-guard draw): started from the edge, +12 nm of defocus
    came back as -5.6 nm with a 59 pm error bar and every recipe guard green. The refusal reads the
    grid rather than the answer, so a legitimate truth AT the edge is refused
    too — a minimum on the endpoint cannot be told from one past it — which
    makes the usable capture range strictly inside ``+-c1_search_m``. Widening
    the search works and is measured (at ``+-16 nm`` every truth to ``+-12 nm``
    comes back inside 6 sigma), but a wrong lattice constant lands in the same
    refusal, so a wider grid can answer a wrong declaration instead of refusing
    it.

    ``stride`` decimates the in-disc pixels. Measured (DESIGN §3.19): ``C1``
    and ``A1`` survive every stride to 4 while ``B2``/``A2`` degrade past 2, so
    2 is the default and 4 is what a test that only asserts ``C1`` and ``A1``
    should spend.

    ``max_iterations`` is a budget and not a target. Measured over 27 runs
    through ``recipes.measure_aberrations``, the loop settles in 8 to 61
    iterations, so the 60 this shipped with ran out on about one run in
    twenty-seven, and every caller that did not pass the parameter inherited
    that. 300 is ~5x the worst measured; a generous ceiling costs wall time
    only on fits that were going to be refused anyway, and
    :attr:`AberrationFit.converged` is what says which happened.
    """
    if len(patterns) < 2:
        raise ValueError(
            "a chi fit needs at least two patterns at DIFFERENT defocus: with one "
            "free phase per lune a single pattern cannot tell chi from -chi, so the "
            "sign of every aberration is unrecoverable from it"
        )
    if len(defocus_offsets_m) != len(patterns):
        raise ValueError(
            f"one offset per pattern: {len(defocus_offsets_m)} offsets for {len(patterns)} patterns"
        )
    offsets = [float(value) for value in defocus_offsets_m]
    distinct = len({*offsets})
    if distinct < 2:
        # The general form of the two-pattern refusal above: what breaks the
        # chi -> -chi degeneracy is two DISTINCT applied defocus values, not
        # two frames. Sixteen exposures at one defocus are sixteen copies of
        # one pattern, and the series is refused for the same reason.
        raise ValueError(
            f"this series has {distinct} distinct defocus value(s) across {len(offsets)} "
            f"patterns, so every pattern in it was taken at one defocus and the series "
            f"carries no more than one pattern does: chi and -chi still fit it equally "
            f"well. Apply a known defocus offset between them"
        )
    groups = tuple(fit)
    unknown = [name for name in groups if name not in _GROUPS]
    if unknown:
        raise ValueError(f"unknown aberration group(s) {unknown}; known: {sorted(_GROUPS)}")
    slots = sorted({slot for name in groups for slot in _GROUPS[name]})
    if radial_c3:
        slots.append(7)
    if not slots:
        raise ValueError("nothing to fit: `fit` named no groups and radial_c3 is off")
    if not geometry.orders_inv_m:
        # Without a lune there is no chi difference anywhere on the pattern:
        # the design matrix is the two background columns, the aberrations
        # touch nothing in it, and the loop below would hand back the C1
        # grid's starting point with a sigma beside it. A measurement of
        # nothing, formatted as a measurement.
        raise ValueError(
            "this geometry carries no orders at all, so it has no lune and no chi "
            "difference for the fit to read: every aberration is invisible to it. "
            "Build the geometry from `hexagonal_orders` (whose own reach rule keeps "
            "the orders that overlap) rather than from an empty order set"
        )
    design = _Design(geometry, stride=stride)
    flat: list[np.ndarray] = []
    for index, pattern in enumerate(patterns):
        values = np.asarray(pattern, dtype=np.float64)
        if values.shape != tuple(geometry.shape):
            raise ValueError(
                f"pattern {index} has shape {values.shape}, but this geometry describes "
                f"{tuple(geometry.shape)}"
            )
        flat.append(values.ravel()[design.index])
    total = float(sum(float(((values - values.mean()) ** 2).sum()) for values in flat))
    if total <= 0.0:
        raise ValueError("these patterns have no variance at all; there is nothing to fit")

    free = np.array(slots, dtype=int)
    theta = np.zeros(len(_PARAMETERS))
    # The C1 grid: Levenberg-Marquardt from a single guess lands in whichever
    # trough of the fringe-count landscape it started in. Only when C1 is FREE
    # — a held term is held at zero, and a grid would leave it somewhere else.
    if 0 in slots:
        grid = np.arange(
            c1_guess_m - abs(c1_search_m),
            c1_guess_m + abs(c1_search_m) + 0.5 * c1_step_m,
            c1_step_m,
        )
        costs = [
            _profiled_cost(np.array([value, *theta[1:]]), design, flat, offsets) for value in grid
        ]
        # THE GRID'S OWN MINIMUM, and not the answer, is what says the truth is
        # outside the window: a minimum sitting ON an endpoint means the cost
        # was still falling where the grid ran out. Read off the answer
        # instead, this could not tell a legitimate truth at the edge of the
        # search from one beyond it — the +4 nm row of DESIGN §3.19 table 4c
        # answers +4.017 nm with the search widened, a good measurement that
        # looks identical to a bad one from here.
        # A one-point grid is exempt because it has no interior to be inside:
        # it says nothing either way, and refusing every fit made with one
        # would be reading evidence out of an empty set.
        winner = int(np.argmin(costs))
        if grid.size > 1 and winner in (0, grid.size - 1):
            raise ValueError(
                f"the C1 coarse grid's minimum sits on the "
                f"{'lower' if winner == 0 else 'upper'} edge of its own search window "
                f"({grid[winner] * 1e9:+.2f} nm): the cost is still falling where the grid "
                f"runs out, so the defocus these patterns carry is outside this fit's C1 "
                f"capture range of {c1_guess_m * 1e9:+.2f} +/- {abs(c1_search_m) * 1e9:.2f} "
                f"nm. Started from that edge anyway the fit answers a plausible number with a "
                f"picometre error bar and every guard green — measured on the twin, a truth of "
                f"+12 nm comes back as -5.3 nm at 156 of its own sigma (DESIGN §3.19 table 4c) "
                f"— which is why this is refused rather than reported. Two ways out and they "
                f"are not equivalent: FOCUS THE COLUMN (`recipes.AutofocusParabola`), which is "
                f"the one to reach for because the lattice check that guards this recipe wants "
                f"a focused column anyway; or widen `c1_search_m` deliberately — measured on "
                f"the twin, a +-16 nm search answers a +12 nm column at +11.996 nm, 0.1 of its "
                f"own sigma, at the cost of four times the grid. And check `lattice_a_m` before "
                f"widening: a declared lattice that is not this sample's moves the fringe "
                f"frequency, so the C1 that fits it falls outside the window too, and a wider "
                f"search then answers the wrong declaration instead of refusing it."
            )
        theta[0] = grid[winner]

    residual = _profiled_residual(theta, design, flat, offsets)
    cost = float(residual @ residual)
    damping = 1e-3
    iterations = 0
    # False until the loop stops for a REASON — a step that cannot improve the
    # cost (a minimum, to numerical precision) or a gain that has gone to
    # nothing. Falling out of the `for` is running out of budget, which is a
    # different answer and is reported as one.
    converged = False
    for _ in range(int(max_iterations)):
        jacobian = _jacobian(theta, residual, free, design, flat, offsets)
        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ residual
        improved = False
        gain = 0.0
        for _attempt in range(30):
            try:
                step = np.linalg.solve(
                    normal + damping * np.diag(np.diag(normal) + 1e-30), gradient
                )
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue
            candidate = theta.copy()
            candidate[free] -= step
            trial = _profiled_residual(candidate, design, flat, offsets)
            trial_cost = float(trial @ trial)
            if trial_cost < cost:
                gain = cost - trial_cost
                theta, residual, cost = candidate, trial, trial_cost
                damping = max(damping * 0.3, 1e-12)
                improved = True
                break
            damping *= 10.0
        if not improved:
            converged = True
            break
        iterations += 1
        if gain < 1e-11 * max(cost, 1e-300):
            converged = True
            break

    jacobian = _jacobian(theta, residual, free, design, flat, offsets)
    degrees = residual.size - free.size - design.columns * len(flat)
    variance = cost / max(degrees, 1)
    # A singular normal matrix means at least one free parameter moves the
    # profiled residual not at all — the data does not constrain it — and the
    # old branch answered that with a NaN sigma beside a real-looking
    # aberration. A NaN error bar is not an error bar, and a caller reading
    # `sigma["C1"]` gets something that fails every comparison it is put in
    # silently. Refuse by name instead, and say which parameters were free.
    try:
        covariance = variance * np.linalg.inv(jacobian.T @ jacobian)
        deviations = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            f"this fit's normal matrix is singular, so it has no error bars: at least "
            f"one of the free parameters {[_PARAMETERS[slot] for slot in free]} does not "
            f"move the residual at all on these patterns. Hold the terms the data "
            f"cannot carry (`fit=`), or take the series at a dose and a defocus spread "
            f"that put fringes in the lunes"
        ) from exc
    if not np.all(np.isfinite(deviations)):
        raise ValueError(
            f"this fit's error bars came back non-finite for at least one of the free "
            f"parameters {[_PARAMETERS[slot] for slot in free]}, which is a covariance "
            f"the data does not support rather than a wide one. Hold the terms the data "
            f"cannot carry (`fit=`)"
        )
    sigma = {
        _PARAMETERS[slot]: float(value)
        for slot, value in zip(free, deviations)
        if slot < len(CONTROL_NAMES)
    }
    c3_sigma = next((float(value) for slot, value in zip(free, deviations) if slot == 7), None)
    return AberrationFit(
        aberrations=_aberrations_from(theta),
        sigma=sigma,
        c3_m=float(theta[7]) if radial_c3 else None,
        c3_sigma_m=c3_sigma,
        residual=float(cost / total),
        orders_used=len(design.lunes),
        overlap_fraction=design.overlap_fraction,
        iterations=iterations,
        patterns=len(flat),
        converged=converged,
        frame_rotation_rad=0.0,
    )


def scan_azimuth(
    patterns: Sequence[np.ndarray],
    *,
    aperture_rad: float,
    ht_v: float,
    angular_pixel_rad: tuple[float, float],
    shape: tuple[int, int],
    lattice_a_m: float,
    defocus_offsets_m: Sequence[float],
    shells: int = 3,
    edge_margin_rad: float = 0.0,
    stride: int = 4,
    step_rad: float = math.radians(2.5),
    c1_search_m: float = 4e-9,
    c1_step_m: float = 1e-9,
) -> tuple[float, float]:
    """Where this lattice sits on this pattern: ``(azimuth, contrast)``.

    One unknown angle over ``[0, 60)`` degrees — the hexagonal set's own
    symmetry — scored by the **same profiled cost the fit minimises**, so the
    scan and the fit cannot disagree about what "explains the pattern" means.
    Measured on the twin (DESIGN §3.19): one clean minimum at the truth, and
    a 24-point grid at ``stride = 4`` costs a few seconds.

    ``contrast`` is ``(worst - best) / worst`` over the grid, and it is the
    number that says the scan found anything at all: a lattice that is not on
    this pattern reads the same cost at every azimuth. The caller decides what
    contrast is enough; this function reports and does not refuse, because the
    bar is a recipe's policy and not an estimator's.

    **This is an ANGLE detector and it verifies nothing about ``|g|``.** The
    scan turns the order set; it never changes its scale, so a declared lattice
    constant wrong by a factor still reads a contrast close to the truth's.
    Measured on the twin's own 10 ms series: contrast 0.1096 at MoS2's true
    316 pm, 0.1059 at 350 pm, 0.0519 at 730, 0.0109 at 1000, 0.0058 at 1500.
    The reported ``C1`` at that same 350 pm is +4.43 nm against a truth of
    +1.00 — 39 of its own sigma at stride 4, and 3.3 nm out at 72 sigma at
    ``MeasureAberrations``' own defaults — while this scan reports a contrast
    indistinguishable from the true lattice's. (Both needed a widened
    ``c1_search_m`` to be taken at all: the wrong scale puts that ``C1``
    outside :func:`fit_aberrations`' capture range, which refuses it — for a
    reason that names defocus and is not a check on the lattice.) Whatever checks ``lattice_a_m``,
    it is not this function, and nothing in this module checks it today
    (``recipes.measure_aberrations``' module docstring records what was tried).

    Deriving the azimuth from a scanned IMAGE's FFT instead would be wrong
    here and the twin says why: the image plane and the diffraction plane are
    separated by a rotation that has to be measured on each column; on the
    twin it is ``camera_rotation_rad``, zero unless a config sets it (DESIGN
    §3.19 measured its tables at 0.8105 rad).
    """
    if not patterns:
        raise ValueError("an azimuth scan needs at least one pattern")
    if not step_rad > 0.0:
        raise ValueError(f"step_rad must be positive, got {step_rad}")
    period = math.pi / 3.0
    grid = np.arange(0.0, period, float(step_rad))
    c1_grid = np.arange(-abs(c1_search_m), abs(c1_search_m) + 0.5 * c1_step_m, c1_step_m)
    costs: list[float] = []
    for azimuth in grid:
        orders, labels = hexagonal_orders(
            lattice_a_m,
            azimuth_rad=float(azimuth),
            ht_v=ht_v,
            aperture_rad=aperture_rad,
            shells=shells,
        )
        geometry = DiscGeometry(
            aperture_rad=aperture_rad,
            ht_v=ht_v,
            angular_pixel_rad=angular_pixel_rad,
            shape=shape,
            orders_inv_m=orders,
            order_labels=labels,
            edge_margin_rad=edge_margin_rad,
        )
        design = _Design(geometry, stride=stride)
        flat = [np.asarray(p, dtype=np.float64).ravel()[design.index] for p in patterns]
        theta = np.zeros(len(_PARAMETERS))
        costs.append(
            min(
                _profiled_cost(np.array([value, *theta[1:]]), design, flat, defocus_offsets_m)
                for value in c1_grid
            )
        )
    best = int(np.argmin(costs))
    worst = float(max(costs))
    contrast = 0.0 if worst <= 0.0 else float((worst - costs[best]) / worst)
    return float(grid[best]), contrast


# -- the tilt tableau -------------------------------------------------------
#
# The tilt-transfer relations, derived here rather than quoted, by substituting
# ``omega -> omega + tau`` into :func:`physics.aberrations.chi` and collecting
# the terms QUADRATIC in ``omega`` (the ones an image reads as a focus and an
# astigmatism). With this tree's convention — ``chi = (2 pi / lambda) Re[ C1/2
# w wbar + A1/2 wbar^2 + B2 w^2 wbar + A2/3 wbar^3 + C3/4 (w wbar)^2 ]`` —
# they are::
#
#     C1(tau) = C1 + 4 Re(B2 tau) + 2 C3 |tau|^2
#     A1(tau) = A1 + 2 conj(B2) tau + 2 A2 conj(tau) + C3 tau^2
#
# Both factors are this convention's and not a textbook's: the ``2`` on
# ``C3 |tau|^2`` follows from ``|w + tau|^4``, whose degree-two part is
# ``4 |w|^2 |tau|^2 + 2 Re(w^2 conj(tau)^2)`` — half of it round and half of it
# astigmatic, which is the classic "a tilt on a Cs column costs twice the
# defocus it costs astigmatism". A tableau that assumed a coefficient of 1
# would report a round term half again too large.
#
# The second line is where ``A2`` lives, and it is the whole reason this route
# is a cross-check: an image metric is blind to an astigmatism azimuth to five
# parts in ten thousand, so a tableau of focus vertices reads the
# first line and nothing else.


@dataclass(frozen=True)
class ZemlinFit:
    """What a tableau of tilt-induced defocus says about ``B2``.

    ``b2_m`` and ``round_term_m`` come from one linear least-squares solve of

        vertex(tau) = vertex(0) - 4 Re(B2 tau) - R |tau|^2

    over the tilts. The **sign** is the one an image reports and not the one
    the transfer relation above states: an autofocus finds the defocus SETTING
    that cancels the tilt-induced defocus, so the vertex moves AGAINST
    ``4 Re(B2 tau)``. A tableau coded straight from ``C1(tau) = C1 +
    4 Re(B2 tau) + 2 C3 |tau|^2`` reports ``-B2``.

    ``round_term_m`` is the ``|tau|^2`` coefficient, which the relation above
    makes ``2 C3`` on a clean column — and it is **not** a clean ``2 C3``:
    measured on the twin with ``C3 = 0`` and ``B2 = 40 nm`` it still reads a
    nonzero term, because the tilt also induces the astigmatism of the second
    line and a three-point parabola fitted to a reshaped metric curve is a
    biased estimator of its peak. Reported under a name that does not claim to
    be ``C3``, which is the whole point of the name.

    ``A2`` is absent by construction. It enters the tilt-induced ASTIGMATISM,
    which an image metric cannot read. That is why this is a cross-check on
    ``B2`` and the CBED fit of :func:`fit_aberrations` is the primary.

    **The frame is the one the TILTS were given in.** ``Re(B2 tau)`` is a
    scalar, so it is invariant under a rotation applied to both — which means
    a tableau driven by a column-frame tilt and divided by that same
    column-frame tilt answers in the **column's** frame, where
    :class:`AberrationFit` answers in the camera's. That holds even where the
    beam grid is the crystal's and turns the aperture off the commanded axis,
    because the divisor is the whole tilt and not the aperture's share.
    ``physics.aberrations.rotate_aberrations`` is the map between the two
    frames, and its angle has to be measured on each column (DESIGN §3.19).

    ``b2_sigma_m``, ``round_sigma_m`` and ``residual_m`` are ``nan`` for a
    tableau of exactly four tilts: four unknowns on four points leave no
    degree of freedom, and a zero error bar there would be a precision claim
    made out of nothing.
    """

    b2_m: complex
    b2_sigma_m: tuple[float, float]
    round_term_m: float
    round_sigma_m: float
    defocus_at_zero_m: float
    residual_m: float
    tilts: int
    #: ``(tilt_x, tilt_y, vertex)`` per point, in the order they were measured
    #: — the evidence, carried the way :class:`analysis.focus.FocusEstimate`
    #: carries its own three probes. The tilts here are the ones this fit
    #: DIVIDED BY, so a reader can check the divisor against the frames'
    #: records rather than trusting that the caller passed the right one.
    probes: tuple[tuple[float, float, float], ...] = ()
    #: The focus-bracket step every vertex was measured at, or ``nan`` when the
    #: caller did not say. It is not decoration: the metric curve is not a
    #: parabola, so a vertex moves **73 to 82 pm** between a ±2 nm and a ±4 nm
    #: step on an unchanged column, at either dwell
    #: (``analysis.focus``, DESIGN §3.19 table 2), and a tableau DIFFERENCES
    #: vertices — 75 pm of step is 2.8 nm of ``B2`` at a 6.6 mrad quantum. A tableau whose brackets were not all measured at one
    #: step is not comparable with itself, and this is the field that says so.
    step_m: float = math.nan


def zemlin_design(tilts_rad: Sequence[tuple[float, float]]) -> np.ndarray:
    """The tableau's design matrix, and the two refusals that read only tilts.

    Split out of :func:`zemlin_b2` so a plan can refuse a tilt set that cannot
    answer BEFORE it spends a focus series at every point of it — the same
    discipline ``recipes/autofocus_parabola.py`` keeps when it refuses an
    unanswerable configuration ahead of any beam time.
    """
    if len(tilts_rad) < 4:
        raise ValueError(
            f"a tableau has four unknowns (the focus at zero tilt, B2.x, B2.y and the "
            f"round term), so it needs at least four tilts; got {len(tilts_rad)}"
        )
    tx = np.array([float(t[0]) for t in tilts_rad])
    ty = np.array([float(t[1]) for t in tilts_rad])
    design = np.stack([np.ones_like(tx), -4.0 * tx, 4.0 * ty, -(tx * tx + ty * ty)], axis=1)
    # The rank test is the honest refusal: four tilts on one axis leave B2.y
    # and the round term unidentifiable from each other, and lstsq would
    # answer anyway.
    if np.linalg.matrix_rank(design, tol=1e-9 * float(np.abs(design).max())) < 4:
        raise ValueError(
            "this tilt set cannot separate the tableau's four unknowns; tilt on BOTH "
            "axes and include at least one magnitude other than zero on each"
        )
    return design


def zemlin_b2(
    tilts_rad: Sequence[tuple[float, float]],
    defocus_m: Sequence[float],
    *,
    step_m: float = math.nan,
) -> ZemlinFit:
    """``B2`` and a round term from the defocus a beam tilt induces.

    ``tilts_rad`` are the **whole** tilts the illumination was given, and on a
    column with a quantised beam grid that is
    ``extra["beam_tilt_aperture_rad"] + extra["beam_tilt_residual_rad"]``
    (equal to ``extra["beam_tilt_rad"]``, the request, by construction) and
    **not** the aperture's share alone. The quantised part moves the lit disc
    and the remainder stays inside ``chi(omega + tau)`` — DESIGN §3.18's "the
    sub-quantum remainder stays in χ(ω + τ), exactly where the whole tilt used
    to be" — and the induced defocus is ``4 Re(B2 tau)`` over their SUM,
    measured against ``chi`` itself to twelve figures
    (``tests/test_zemlin_tableau.py``). A tableau divided by the aperture
    alone reports ``B2`` scaled by ``|aperture| / |aperture + residual|``, and
    a sub-quantum tilt that moves no disc at all would read as infinite
    ``B2``. ``defocus_m`` are the focus positions measured at those tilts, and
    ``step_m`` is the bracket step they were all measured at.

    Linear in its four unknowns, so this is one ``lstsq`` and the sigma is the
    ordinary least-squares one from the residual and ``(A^T A)^-1``. That
    sigma is the scatter of the VERTICES about the tableau's own model — it is
    not propagated from each vertex's own error bar, which is a precision
    under a different model (``analysis.focus.FocusEstimate``), and on a
    five-point cross it rests on a single degree of freedom.
    """
    if len(tilts_rad) != len(defocus_m):
        raise ValueError(
            f"one defocus per tilt: {len(defocus_m)} defocus values for "
            f"{len(tilts_rad)} tilts"
        )
    design = zemlin_design(tilts_rad)
    values = np.asarray(defocus_m, dtype=np.float64)
    solution, *_ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ solution
    degrees = values.size - 4
    if degrees > 0:
        variance = float(residual @ residual) / degrees
        deviations = np.sqrt(
            np.clip(np.diag(variance * np.linalg.inv(design.T @ design)), 0.0, None)
        )
        rms = math.sqrt(variance)
    else:
        # Four tilts determine four unknowns exactly. There is no residual, so
        # there is no error bar — nan, not zero.
        deviations = np.full(4, math.nan)
        rms = math.nan
    return ZemlinFit(
        b2_m=complex(float(solution[1]), float(solution[2])),
        b2_sigma_m=(float(deviations[1]), float(deviations[2])),
        round_term_m=float(solution[3]),
        round_sigma_m=float(deviations[3]),
        defocus_at_zero_m=float(solution[0]),
        residual_m=float(rms),
        tilts=int(values.size),
        probes=tuple(
            (float(tilt[0]), float(tilt[1]), float(value))
            for tilt, value in zip(tilts_rad, values, strict=True)
        ),
        step_m=float(step_m),
    )


__all__ = [
    "AberrationFit",
    "DiscGeometry",
    "ZemlinFit",
    "fit_aberrations",
    "hexagonal_orders",
    "overlap_phase",
    "scan_azimuth",
    "zemlin_b2",
    "zemlin_design",
]
