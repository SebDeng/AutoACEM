"""Single-atom electron scattering: the cross sections everything else is built on.

Cross sections use the Lobato & Van Dyck (2014) electron scattering factors
(``autoacem_optics.wave.lobato``) with the convention of AutoACEM's twin TEM physics
(``autoacem.adapters.tem_optics``, ``tem_optics`` below):
dsigma/dOmega = gamma^2 |f_e(theta / lambda)|^2 in A^2/sr, small-angle, theta = lambda q, q = 2
sin(theta/2)/lambda ~ theta/lambda in 1/A; sigma(> b) = 2 pi lambda^2 gamma^2 * integral f_e(q)^2 q
dq from b/lambda. Inelastic scattering follows Lenz: sigma_in = (20 / Z) sigma_el, characteristic
angle theta_E = 13.5 Z eV / (2 E0).

Validation anchors (the tests check them; computed with ``tem_optics`` and checked
against the wave twin):
- amorphous carbon (2.0 g/cm3) elastic mean free path ~246 nm at 300 kV, ~103 nm at 80 kV;
- monolayer MoS2 (a = 3.16 A) HAADF fraction 61-200 mrad with a 30 mrad probe at 80 kV
  ~4.6e-3 (the wave twin gives 4.3e-3).

Integration grid: geometric in q from 1e-5 1/A, trapezoid in log q (as
``tem_optics``), up to THETA_MAX_RAD = 0.6 rad rather than ``tem_optics``' q = 12
1/A (0.24 rad at 300 kV). The total cross section differs by ~0.2%, but the tail
between 0.24 and 0.6 rad decides how many electrons a micrometre of material
throws past a 200 mrad HAADF ring, and the Monte Carlo references this package
is validated against integrate to 0.6 rad. Past that the
small-angle model is not physics anyway.

API:

- ``gamma(ht_v)``, ``wavelength_a(ht_v)`` (via ``autoacem_optics.aberrations.wavelength_m``).
- ``dsigma_domega(z, ht_v, theta_rad)`` -> array, A^2/sr.
- ``elastic_sigma_a2(z, ht_v, theta_min_rad=0.0, theta_max_rad=None)`` -> float, cached.
- ``inelastic_sigma_a2(z, ht_v)``, ``inelastic_angle_rad(z, ht_v)``,
  ``inelastic_fraction_outside(z, ht_v, acceptance_rad)``.
- ``phase_mu(phase, ht_v)`` -> (mu_elastic, mu_inelastic): expected events per unit
  amount of the phase (sum of n_Z sigma_Z).
- ``single_event_cdf(phase, ht_v)`` and ``single_event_fraction(phase, ht_v,
  theta_rad)``: the composition-weighted single-event angular distribution.
- ``angle_sampler(phase, ht_v, rng)`` -> ``draw(n)``: single-event elastic angles
  for a phase (composition-weighted), for the Monte Carlo in ``phasetable``.
- ``disc_annulus_fraction(theta_shift_rad, alpha_rad, inner_rad, outer_rad)`` -> array:
  the fraction of a uniform disc of radius ``alpha`` displaced by ``theta_shift``
  that lands inside the annulus (exact circle-lens areas).
- ``ring_kernel(theta_rad, alpha_rad, inner_rad, outer_rad, offset_rad=0.0)``: the
  same fraction for a scattering angle theta of random azimuth added to a disc
  centred at ``offset_rad`` (descan error), averaged over the azimuth.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from autoacem_optics.aberrations import wavelength_m
from autoacem_optics.wave.lobato import scattering_factor

from .materials import Phase

_REST_ENERGY_EV = 510_998.95
#: Lower end of the q integrals, 1/A (as ``tem_optics``).
_Q_MIN = 1e-5
_Q_SAMPLES = 4000
#: Upper end of every angular integral and of the sampled distributions, rad.
THETA_MAX_RAD = 0.6
#: Lenz's ratio of inelastic to elastic cross section, sigma_in / sigma_el = 20 / Z.
LENZ_NUMERATOR = 20.0
#: Lenz's mean energy loss per unit Z, eV: theta_E = 13.5 Z eV / (2 E0).
LENZ_MEAN_LOSS_EV_PER_Z = 13.5
#: The inelastic halo is cut where the Lorentzian is no longer the physics (as tem_optics).
INELASTIC_CUTOFF_RAD = 10e-3


def gamma(ht_v: float) -> float:
    """The relativistic factor of an electron accelerated through ``ht_v`` volts."""
    return 1.0 + float(ht_v) / _REST_ENERGY_EV


def wavelength_a(ht_v: float) -> float:
    """The relativistic electron wavelength, A."""
    return wavelength_m(float(ht_v)) * 1e10


def dsigma_domega(z: int, ht_v: float, theta_rad: Any) -> np.ndarray:
    """Elastic differential cross section of one atom, A^2/sr: gamma^2 f_e(theta/lambda)^2."""
    lam = wavelength_a(ht_v)
    q = np.asarray(theta_rad, dtype=np.float64) / lam
    f = np.asarray(scattering_factor(int(z), q * q), dtype=np.float64)
    return gamma(ht_v) ** 2 * f * f


def _q_grid(ht_v: float, theta_min_rad: float, theta_max_rad: float) -> np.ndarray | None:
    lam = wavelength_a(ht_v)
    q0 = max(theta_min_rad / lam, _Q_MIN)
    q1 = theta_max_rad / lam
    if q1 <= q0:
        return None
    return np.geomspace(q0, q1, _Q_SAMPLES)


@lru_cache(maxsize=8192)
def _elastic_sigma(z: int, ht_v: float, theta_min_rad: float, theta_max_rad: float) -> float:
    q = _q_grid(ht_v, theta_min_rad, theta_max_rad)
    if q is None:
        return 0.0
    lam = wavelength_a(ht_v)
    f = np.asarray(scattering_factor(z, q * q), dtype=np.float64)
    integrand = f * f * q * q  # f^2 q dq = f^2 q^2 d(ln q)
    integral = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(q))))
    return 2.0 * math.pi * lam * lam * gamma(ht_v) ** 2 * integral


def elastic_sigma_a2(
    z: int, ht_v: float, theta_min_rad: float = 0.0, theta_max_rad: float | None = None
) -> float:
    """Elastic cross section of one atom for scattering between the two angles, A^2.

    sigma = 2 pi lambda^2 gamma^2 * integral f_e(q)^2 q dq over q = theta / lambda;
    ``theta_max_rad`` defaults to :data:`THETA_MAX_RAD`. Cached.
    """
    t1 = THETA_MAX_RAD if theta_max_rad is None else float(theta_max_rad)
    return _elastic_sigma(int(z), float(ht_v), max(float(theta_min_rad), 0.0), t1)


def inelastic_sigma_a2(z: int, ht_v: float) -> float:
    """Lenz: the inelastic cross section is 20 / Z of the elastic one, A^2."""
    return elastic_sigma_a2(z, ht_v) * LENZ_NUMERATOR / float(z)


def inelastic_angle_rad(z: int, ht_v: float) -> float:
    """Lenz's characteristic angle of the inelastic halo, theta_E = 13.5 Z eV / (2 E0), rad."""
    return LENZ_MEAN_LOSS_EV_PER_Z * float(z) / (2.0 * float(ht_v))


def inelastic_fraction_outside(z: int, ht_v: float, acceptance_rad: float) -> float:
    """Fraction of the Lenz halo (2-D Lorentzian, cut at 10 mrad) outside ``acceptance_rad``.

    The halo's mass inside beta is ln(1 + beta^2/theta_E^2) / ln(1 + cut^2/theta_E^2);
    an acceptance at or beyond the cut loses nothing.
    """
    beta = float(acceptance_rad)
    if beta >= INELASTIC_CUTOFF_RAD:
        return 0.0
    if beta <= 0.0:
        return 1.0
    te = inelastic_angle_rad(z, ht_v)
    return 1.0 - math.log1p((beta / te) ** 2) / math.log1p((INELASTIC_CUTOFF_RAD / te) ** 2)


@lru_cache(maxsize=1024)
def phase_mu(phase: Phase, ht_v: float) -> tuple[float, float]:
    """(elastic, inelastic) expected events per unit amount of ``phase``: sum n_Z sigma_Z."""
    mu_el = sum(n * elastic_sigma_a2(z, ht_v) for z, n in phase.composition)
    mu_in = sum(n * inelastic_sigma_a2(z, ht_v) for z, n in phase.composition)
    return float(mu_el), float(mu_in)


@lru_cache(maxsize=256)
def single_event_cdf(phase: Phase, ht_v: float) -> tuple[np.ndarray, np.ndarray]:
    """(theta grid, CDF) of one elastic event's angle in ``phase``, composition-weighted.

    The density is sum_Z n_Z dsigma_Z/dOmega: choosing the element with weight
    n_Z sigma_Z and then its angle is the same distribution. Integrated on the
    same log-q grid as the cross sections; the CDF is 0 at the grid's first
    angle and exactly 1 at THETA_MAX_RAD. Arrays are read-only (cached).
    """
    q = _q_grid(ht_v, 0.0, THETA_MAX_RAD)
    assert q is not None
    lam = wavelength_a(ht_v)
    theta = q * lam
    dens = np.zeros_like(theta)
    for z, n in phase.composition:
        dens += n * dsigma_domega(z, ht_v, theta)
    w = 2.0 * math.pi * theta * theta * dens  # 2 pi theta dsigma/dOmega dtheta, per d ln theta
    seg = 0.5 * (w[1:] + w[:-1]) * np.diff(np.log(theta))
    cdf = np.concatenate([[0.0], np.cumsum(seg)])
    if cdf[-1] <= 0.0:
        raise ValueError(f"phase {phase.key!r} has no scattering")
    cdf /= cdf[-1]
    theta.setflags(write=False)
    cdf.setflags(write=False)
    return theta, cdf


def single_event_fraction(phase: Phase, ht_v: float, theta_rad: Any) -> np.ndarray:
    """Fraction of one elastic event's angles below ``theta_rad`` (interpolated in log theta)."""
    theta, cdf = single_event_cdf(phase, ht_v)
    t = np.asarray(theta_rad, dtype=np.float64)
    with np.errstate(divide="ignore"):
        lt = np.log(np.maximum(t, 0.0))
    return np.interp(lt, np.log(theta), cdf, left=0.0, right=1.0)


def angle_sampler(
    phase: Phase, ht_v: float, rng: np.random.Generator
) -> Callable[[int], np.ndarray]:
    """``draw(n)``: n single-event elastic angles (rad) of ``phase``, by inverse CDF.

    The inverse is interpolated in log theta, where the CDF is smooth over the
    six decades the distribution spans. Deterministic for a given ``rng`` state.
    """
    theta, cdf = single_event_cdf(phase, ht_v)
    log_theta = np.log(theta)

    def draw(n: int) -> np.ndarray:
        return np.exp(np.interp(rng.random(int(n)), cdf, log_theta))

    return draw


def _lens_area(d: np.ndarray, r: float, big: float) -> np.ndarray:
    """Intersection area of circles of radii ``r`` and ``big`` whose centres are ``d`` apart."""
    if r <= 0.0 or big <= 0.0:
        return np.zeros_like(d)
    small, large = min(r, big), max(r, big)
    if math.isinf(large):
        return np.full_like(d, math.pi * small * small)
    inside = d <= large - small
    apart = d >= r + big
    ds = np.where(inside | apart, r + big, d)  # any value that keeps the formula finite
    c1 = np.clip((ds * ds + r * r - big * big) / (2.0 * ds * r), -1.0, 1.0)
    c2 = np.clip((ds * ds + big * big - r * r) / (2.0 * ds * big), -1.0, 1.0)
    k = (-ds + r + big) * (ds + r - big) * (ds - r + big) * (ds + r + big)
    lens = r * r * np.arccos(c1) + big * big * np.arccos(c2) - 0.5 * np.sqrt(np.maximum(k, 0.0))
    return np.where(inside, math.pi * small * small, np.where(apart, 0.0, lens))


def disc_annulus_fraction(
    theta_shift_rad: Any, alpha_rad: float, inner_rad: float, outer_rad: float
) -> np.ndarray:
    """Fraction of a uniform disc (radius ``alpha``) centred ``theta_shift`` off-axis in [inner, outer).

    Exact: (lens(d, alpha, outer) - lens(d, alpha, inner)) / (pi alpha^2). An
    ``alpha`` of 0 is a point probe (the indicator of the annulus); ``outer`` may
    be infinite.
    """
    d = np.abs(np.asarray(theta_shift_rad, dtype=np.float64))
    alpha, b1, b2 = float(alpha_rad), max(float(inner_rad), 0.0), float(outer_rad)
    if b2 <= b1:
        return np.zeros_like(d)
    if alpha <= 0.0:
        return ((d >= b1) & (d < b2)).astype(np.float64)
    outer = _lens_area(d, alpha, b2)
    inner = _lens_area(d, alpha, b1) if b1 > 0.0 else 0.0
    return np.clip((outer - inner) / (math.pi * alpha * alpha), 0.0, 1.0)


def ring_kernel(
    theta_rad: Any,
    alpha_rad: float,
    inner_rad: float,
    outer_rad: float,
    offset_rad: float = 0.0,
    n_azimuth: int = 128,
) -> np.ndarray:
    """Fraction landing in [inner, outer) after a scattering angle theta of random azimuth.

    The incident directions fill a disc of radius ``alpha`` centred at
    ``offset_rad`` (the descan error); scattering by theta moves the disc's
    centre to |offset + theta e^{i phi}|. With no offset this is
    :func:`disc_annulus_fraction`; otherwise the azimuth is averaged by the
    midpoint rule on [0, pi] (the integrand is symmetric).
    """
    t = np.asarray(theta_rad, dtype=np.float64)
    d0 = abs(float(offset_rad))
    if d0 == 0.0:
        return disc_annulus_fraction(t, alpha_rad, inner_rad, outer_rad)
    phi = (np.arange(n_azimuth) + 0.5) * (math.pi / n_azimuth)
    tt = t.reshape(-1, 1)
    shift = np.sqrt(np.maximum(tt * tt + d0 * d0 + 2.0 * tt * d0 * np.cos(phi), 0.0))
    frac = disc_annulus_fraction(shift, alpha_rad, inner_rad, outer_rad).mean(axis=1)
    return frac.reshape(t.shape)


__all__ = [
    "INELASTIC_CUTOFF_RAD",
    "LENZ_MEAN_LOSS_EV_PER_Z",
    "LENZ_NUMERATOR",
    "THETA_MAX_RAD",
    "angle_sampler",
    "disc_annulus_fraction",
    "dsigma_domega",
    "elastic_sigma_a2",
    "gamma",
    "inelastic_angle_rad",
    "inelastic_fraction_outside",
    "inelastic_sigma_a2",
    "phase_mu",
    "ring_kernel",
    "single_event_cdf",
    "single_event_fraction",
    "wavelength_a",
]
