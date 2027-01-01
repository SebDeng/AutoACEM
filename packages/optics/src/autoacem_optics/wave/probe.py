"""The probe as a set of plane waves inside the aperture.

On a periodic cell the probe-forming aperture holds the reciprocal lattice
points ``g = (m/lx, n/ly)`` with ``λ|g| ≤ α``. The probe at position r is
``ψ(r') = Σ_b c_b exp(2πi g_b·r')`` with ``c_b = exp(−iχ(λ g_b + τ))
exp(−2πi g_b·r) / N``; the aberration function is the CEOS series of
:mod:`autoacem_optics.aberrations`, unchanged, so the kernel and the
column speak one notation. ``N`` normalises the wave to unit intensity
over the window it is evaluated on (``W`` pixels: ``Σ|ψ|² = 1``).

PRISM's interpolation factor ``f`` keeps every f-th beam per axis; the wave
those beams make repeats every ``L/f``, which is why a reduce evaluates it
on an ``L/f`` window.

A beam tilt is a displacement of the lit aperture, not only a phase: the set
becomes ``{g : |lambda g - tau| <= alpha}``. The beams sit on a sublattice of
pitch ``f/L``, so the disc-moving part of a tilt is quantised to
``lambda f / L`` — 6.6 mrad at the shipped ``f = 4`` on the 25.28 A cell, and
1.65 mrad at ``f = 1`` on the same cell — and the residual under one quantum
stays in ``chi(omega + tau)``, which is exactly where it was before this
existed. ``Beams`` reports all three numbers, because a caller that is not
told which tilt it got cannot use one.

Moving the aperture needs beams the untilted set does not hold, so a set built
with ``headroom_rad`` covers ``alpha + headroom + half a quantum's diagonal``
and ``at_tilt`` lights the sub-disc. At ``headroom_rad = 0`` — the default —
the aperture cannot move and the whole tilt goes to the residual: today's
physics, byte for byte, and ``Beams.tilt_rad`` of ``(0, 0)`` is the structure
saying so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..aberrations import Aberrations, chi, wavelength_m
from .grid import Grid
from .units import wavelength_a


@dataclass(frozen=True, eq=False)
class Beams:
    m: np.ndarray
    n: np.ndarray
    gx_inv_a: np.ndarray
    gy_inv_a: np.ndarray
    interpolation: int
    #: which beams the aperture lights, (B,) bool; ``None`` means all of them,
    #: which is every set built without tilt headroom.
    lit: np.ndarray | None = None
    #: where the aperture ACTUALLY went — the quantised part of the tilt.
    tilt_rad: tuple[float, float] = (0.0, 0.0)
    #: what is left for ``chi(omega + tau)`` to carry, under one quantum.
    tilt_residual_rad: tuple[float, float] = (0.0, 0.0)
    #: ``lambda f / L`` per axis: the step the lit disc can move by.
    tilt_quantum_rad: tuple[float, float] = (0.0, 0.0)
    #: the aperture semi-angle the lit disc is cut at.
    aperture_rad: float = 0.0
    #: how far beyond the aperture the set was built, so a tilt can move it.
    headroom_rad: float = 0.0
    #: the wavelength the set was selected at, in A — ``lit`` needs it.
    wavelength_a: float = 0.0

    @property
    def count(self) -> int:
        return int(self.m.size)

    @property
    def lit_count(self) -> int:
        """Beams inside the lit aperture — what a probe is normalised by.

        Equal to :attr:`count` for every set built without headroom, which is
        every set that existed before this field did.
        """
        return self.count if self.lit is None else int(self.lit.sum())

    def at_tilt(self, tilt_rad: tuple[float, float]) -> Beams:
        """This set with the aperture moved as far toward ``tilt_rad`` as it can go.

        Three outcomes, and the returned ``Beams`` distinguishes them:

        * no headroom — the aperture cannot move, so ``tilt_rad`` is ``(0, 0)``
          and the whole request is in ``tilt_residual_rad``. That is the twin's
          behaviour before this method existed and it is still the default.
        * inside the headroom — the aperture goes to the nearest point of the
          beam sublattice, ``lit`` selects the moved disc, and the sub-quantum
          remainder is the residual.
        * past the headroom — refused, naming the config field that would fix
          it and what it would cost.
        """
        if self.headroom_rad <= 0.0:
            # The aperture cannot move; the whole tilt is chi's, and an
            # untilted set is returned unchanged so ``is`` still holds.
            if tilt_rad[0] == 0.0 and tilt_rad[1] == 0.0:
                return self
            return replace(
                self,
                tilt_rad=(0.0, 0.0),
                tilt_residual_rad=(float(tilt_rad[0]), float(tilt_rad[1])),
            )
        aperture, residual = split_tilt(
            tilt_rad, self.tilt_quantum_rad, self.headroom_rad, aperture_rad=self.aperture_rad
        )
        # ALWAYS masked once there is headroom, tilt or no tilt: the set covers
        # alpha + headroom + slack, and only the alpha disc is ever lit.
        lam = self.wavelength_a
        lit = (
            lam * np.hypot(self.gx_inv_a - aperture[0] / lam, self.gy_inv_a - aperture[1] / lam)
            <= self.aperture_rad
        )
        return replace(self, lit=lit, tilt_rad=aperture, tilt_residual_rad=residual)


def split_tilt(
    tilt_rad: tuple[float, float],
    quantum_rad: tuple[float, float],
    headroom_rad: float,
    *,
    aperture_rad: float = 0.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """(what the aperture moves by, what is left for chi) for one beam tilt.

    The whole quantisation rule, in one place: the aperture goes to the nearest
    point of the beam sublattice and the sub-quantum remainder stays in
    ``chi(omega + tau)``. With no headroom the aperture cannot move at all and
    the whole tilt is the residual, which is what this kernel did before the
    aperture could move. ``aperture_rad`` only sharpens the refusal message.

    A headroom with no quantum to move in is refused rather than answered: the
    silent reading is 'the aperture cannot move', which is indistinguishable
    from no headroom at all and would make a tilted frame's record a lie.
    """
    tx, ty = float(tilt_rad[0]), float(tilt_rad[1])
    if headroom_rad <= 0.0:
        return (0.0, 0.0), (tx, ty)
    magnitude = math.hypot(tx, ty)
    if magnitude > headroom_rad * (1.0 + 1e-9):
        cost = (
            f" and pay about {((aperture_rad + magnitude) / aperture_rad) ** 2:.1f}x the S-matrix"
            if aperture_rad > 0.0
            else ""
        )
        raise ValueError(
            f"a {magnitude * 1e3:.2f} mrad beam tilt is outside the "
            f"{headroom_rad * 1e3:.2f} mrad this illumination was built to cover: raise "
            f"beam_tilt_headroom_rad{cost}, or ask for less tilt"
        )
    qx, qy = quantum_rad
    if qx <= 0.0 or qy <= 0.0:
        raise ValueError(
            f"a beam set with {headroom_rad * 1e3:.2f} mrad of tilt headroom has no step "
            f"to move by: tilt_quantum_rad is {quantum_rad}. A Beams rebuilt without it "
            f"would report every tilt as 'the aperture cannot move'; build the set through "
            f"beam_indices, which derives the quantum from the grid"
        )
    ax = float(round(tx / qx)) * qx
    ay = float(round(ty / qy)) * qy
    return (ax, ay), (tx - ax, ty - ay)


def beam_indices(
    grid: Grid,
    ht_v: float,
    aperture_rad: float,
    interpolation: int = 1,
    *,
    headroom_rad: float = 0.0,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
) -> Beams:
    f = int(interpolation)
    if f < 1:
        raise ValueError("interpolation must be >= 1")
    if grid.nx % f or grid.ny % f:
        raise ValueError(
            f"interpolation {f} does not divide the grid {grid.nx}x{grid.ny}; "
            f"build the grid with multiple_of={f}"
        )
    alpha = float(aperture_rad)
    if alpha <= 0.0:
        raise ValueError("aperture_rad must be positive")
    headroom = float(headroom_rad)
    if headroom < 0.0:
        raise ValueError(f"headroom_rad must be >= 0, got {headroom_rad}")
    lam = wavelength_a(ht_v)
    quantum = (lam * f / grid.lx_a, lam * f / grid.ly_a)
    # Half a quantum's DIAGONAL of slack: the aperture goes to the NEAREST
    # sublattice point, which can sit that far beyond the requested tilt, and
    # without the slack the outermost lit beams of a large tilt would fall off
    # the edge of the set. With it, the lit count is exactly the untilted count
    # at every tilt inside the headroom (packages/optics/tests/test_wave_probe.py).
    slack = 0.0 if headroom == 0.0 else 0.5 * math.hypot(*quantum)
    band = alpha + headroom + slack
    if band > grid.theta_max_rad(ht_v):
        if headroom == 0.0:
            raise ValueError(
                f"aperture {alpha * 1e3:.1f} mrad lies outside the grid's band "
                f"({grid.theta_max_rad(ht_v) * 1e3:.1f} mrad); use a finer grid"
            )
        raise ValueError(
            f"aperture {alpha * 1e3:.1f} mrad plus {headroom * 1e3:.1f} mrad of tilt "
            f"headroom needs a {band * 1e3:.1f} mrad beam band, outside the grid's "
            f"({grid.theta_max_rad(ht_v) * 1e3:.1f} mrad); use a finer grid or less "
            f"beam_tilt_headroom_rad"
        )
    m = np.fft.fftfreq(grid.nx, d=1.0 / grid.nx).astype(int)  # 0, 1, ..., -1 in FFT order
    n = np.fft.fftfreq(grid.ny, d=1.0 / grid.ny).astype(int)
    mm, nn = np.meshgrid(m, n)  # (ny, nx)
    gx = mm / grid.lx_a
    gy = nn / grid.ly_a
    inside = (lam * np.hypot(gx, gy) <= band) & (mm % f == 0) & (nn % f == 0)
    beams = Beams(
        m=mm[inside].astype(int),
        n=nn[inside].astype(int),
        gx_inv_a=gx[inside].astype(np.float64),
        gy_inv_a=gy[inside].astype(np.float64),
        interpolation=f,
        tilt_quantum_rad=quantum,
        aperture_rad=alpha,
        headroom_rad=headroom,
        wavelength_a=lam,
    )
    return beams.at_tilt(tilt_rad)


def probe_coefficients(
    beams: Beams,
    ht_v: float,
    aberrations: Aberrations,
    positions_a: Any,
    *,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
    defocus_offsets_m: Any = None,
    window_pixels: int,
    xp: Any = np,
) -> Any:
    """(P, B) complex64 coefficients for probes at ``positions_a`` (P, 2) Å.

    ``defocus_offsets_m`` (P,) adds a per-position defocus to
    ``aberrations.c1_m``. It is a pure radial phase on the aperture —
    ``chi_C1 = (pi / lambda) C1 |omega|^2`` — so one extra factor, not a
    second ``chi`` evaluation per sample: that identity is what makes an
    incoherent chromatic sum cost one ``chi`` for the whole quadrature, and it
    is asserted in packages/optics/tests/test_wave_coherence.py to 1e-9 on the coefficients.

    ``None`` (the default) is not the same as an array of zeros: the zeros give
    the same answer, since the factor is then exactly 1, but they still cost a
    (P, B) complex exponential — which is why ``diffraction_series`` passes
    ``None`` for a spread with no defocus axis rather than its zero column.

    ``tilt_rad`` is ADDED to ``beams.tilt_residual_rad``: the beams carry
    whatever part of a tilt the aperture could not move by, and this argument is
    an extra phase-only tilt on top of it. A caller that has already handed its
    tilt to :meth:`Beams.at_tilt` must therefore pass nothing here — passing the
    same tilt again would count its residual twice, which is why
    :func:`~autoacem_optics.wave.smatrix.reduce` passes the moved ``Beams``
    alone.
    """
    if int(window_pixels) < 1:
        raise ValueError(f"window_pixels must be >= 1, got {window_pixels}")
    lam_a = wavelength_a(ht_v)
    lam_m = wavelength_m(ht_v)
    # chi is a numpy function: evaluate the aberration phase on the host from
    # the host beam vectors, then cross to ``xp`` once.
    # The beams' own residual (what at_tilt could not give the aperture) plus
    # whatever extra the caller asks for. Both are zero for every set and every
    # call that existed before the aperture could move.
    tau_x = beams.tilt_residual_rad[0] + float(tilt_rad[0])
    tau_y = beams.tilt_residual_rad[1] + float(tilt_rad[1])
    omega_x = lam_a * beams.gx_inv_a + tau_x
    omega_y = lam_a * beams.gy_inv_a + tau_y
    phase = chi(omega_x, omega_y, aberrations, lam_m)
    aperture_wave = xp.exp(-1j * xp.asarray(phase))  # (B,)
    if beams.lit is not None:
        # A beam the moved aperture does not light carries nothing. Keeping it
        # in the row (rather than dropping the column) is what lets ONE stored
        # S-matrix serve every tilt inside its headroom.
        aperture_wave = aperture_wave * xp.asarray(beams.lit)
    gx = xp.asarray(beams.gx_inv_a)
    gy = xp.asarray(beams.gy_inv_a)
    positions = xp.asarray(positions_a, dtype=xp.float64)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(f"positions_a must have shape (P, 2) in Å, got {tuple(positions.shape)}")
    ramp = xp.exp(-2j * np.pi * (positions[:, 0:1] * gx[None, :] + positions[:, 1:2] * gy[None, :]))
    norm = float(np.sqrt(float(window_pixels) * beams.lit_count))
    coefficients = aperture_wave[None, :] * ramp / norm
    if defocus_offsets_m is not None:
        offsets = xp.asarray(defocus_offsets_m, dtype=xp.float64).reshape(-1, 1)
        if offsets.shape[0] != positions.shape[0]:
            raise ValueError(
                f"one defocus offset per position: got {offsets.shape[0]} offsets for "
                f"{positions.shape[0]} positions"
            )
        # omega is a host array (see chi above); cross to xp once, as the
        # aberration phase does.
        omega2 = xp.asarray(omega_x**2 + omega_y**2)
        coefficients = coefficients * xp.exp(-1j * np.pi * offsets * omega2[None, :] / lam_m)
    return coefficients.astype(xp.complex64)


def probe_wave(
    grid: Grid,
    ht_v: float,
    aperture_rad: float,
    aberrations: Aberrations,
    position_a: tuple[float, float],
    *,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
    headroom_rad: float = 0.0,
    xp: Any = np,
) -> Any:
    """The full-grid vacuum probe (interpolation 1), unit intensity, (ny, nx).

    ``headroom_rad`` lets the tilt move the aperture (and so the far field)
    rather than only the wavefront; at the default of 0 the whole tilt is the
    ``chi(omega + tau)`` it always was.
    """
    beams = beam_indices(grid, ht_v, aperture_rad, 1, headroom_rad=headroom_rad, tilt_rad=tilt_rad)
    c = probe_coefficients(
        beams,
        ht_v,
        aberrations,
        xp.asarray([position_a]),
        window_pixels=grid.pixels,
        xp=xp,
    )[0]
    spectrum = xp.zeros((grid.ny, grid.nx), dtype=xp.complex64)
    spectrum[xp.asarray(beams.n), xp.asarray(beams.m)] = c
    # ifft2 divides by nx*ny; the coefficients are amplitudes of exp(2πi g·r).
    return (xp.fft.ifft2(spectrum) * (grid.nx * grid.ny)).astype(xp.complex64)


__all__ = ["Beams", "beam_indices", "probe_coefficients", "probe_wave", "split_tilt"]
