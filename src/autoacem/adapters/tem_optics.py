"""TEM-mode image physics for the twin: a parallel beam onto a camera (DESIGN §3.29).

Pure functions over values. They compute what a TEM exposure records from
what the specimen is:
- in imaging, mass-thickness contrast through the objective aperture, bright
  or dark field;
- in diffraction, the selected-area pattern.

The specimen is described as per-element areal densities and, for crystalline
phases, their lattices. Two other modules hold the rest:
- the twin's transaction around an exposure (the clock, the dose, the seeded
  stream, the Ceta rule) is in ``adapters.twin_tem_camera``;
- which phases a sample world is made of is in ``adapters.twin_tem_content``.

The physics, and the approximations it states:

* **Scattering is single, kinematic and projected.**
  - Elastic cross-sections are integrated from the Lobato & Van Dyck factors
    with the relativistic gamma.
  - Inelastic ones follow Lenz: sigma_in = sigma_el * 20 / Z, spread as a
    Lorentzian about the beam whose characteristic angle is
    13.5 * Z eV / (2 E0).
  - No dynamical diffraction, no Kikuchi lines, no thermal diffuse
    scattering, no phase contrast, in this module. A 3D crystal's selected-
    area pattern is dynamical: ``adapters.twin_saed`` works out its beams,
    diffuse scattering and Kikuchi lines from Bloch waves, and
    :func:`saed_pattern` puts them on the camera (``Spots``, ``diffuse``).
* **A crystalline layer diffracts as its zero-order Laue zone.**
  - Spots sit at the in-plane reciprocal vectors of its rectangular cell,
    with amplitude gamma * lambda * F(g) / A, where F is the projected
    structure factor (exactly the phase-grating limit the wave kernel
    tends to).
  - When a layer is tilted, a flat Ewald sphere cuts its reciprocal rods.
    That stretches the pattern by 1/cos along the tilt and puts a phase
    exp(-2 pi i t z) on every atom, which is why a bilayer's spots change
    with tilt.
  - In one stack, layers whose spots coincide add amplitudes (this is what
    separates AB from AA). Everything else adds intensities.
* **A cubic polycrystal is powder rings**, kinematic, normalised so that a
  thin film's rings carry what its atoms scatter incoherently.
* **Amorphous material scatters |f|^2** times a weak, illustrative a-C
  structure factor.
* **A kinematic total saturates as 1 - exp(-T).** Ratios are kept, and a
  thick phase cannot scatter more than the whole beam.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from ..physics.wave.lobato import scattering_factor
from ..physics.wave.structure import Crystal, structure_hash
from ..physics.wave.units import wavelength_a

_REST_ENERGY_EV = 510_998.95
_AVOGADRO = 6.02214076e23
#: Upper limit of the cross-section integrals, 1/Å. f_e(q)^2 q has fallen
#: below 1e-6 of its peak for every element by 12 1/Å.
_Q_INTEGRAL_MAX = 12.0
_Q_INTEGRAL_MIN = 1e-5
_Q_INTEGRAL_SAMPLES = 4000
#: Lenz's ratio of inelastic to elastic cross-section, sigma_in / sigma_el = 20 / Z.
_LENZ_NUMERATOR = 20.0
#: Lenz's mean energy loss per unit Z, eV: theta_E = 13.5 Z eV / (2 E0).
_LENZ_MEAN_LOSS_EV_PER_Z = 13.5
#: The inelastic halo is cut where the Lorentzian is no longer the physics.
_INELASTIC_CUTOFF_RAD = 10e-3
#: Spots of one stack closer than this (1/Å) are the same reflection.
_COINCIDENCE_Q = 1e-6
#: Atom heights are grouped into planes this thick (Å) for the tilt phase.
_Z_PLANE_A = 0.25

#: Standard atomic weights, g/mol, for the elements the twin's worlds use.
ATOMIC_WEIGHT: dict[int, float] = {
    1: 1.008,
    5: 10.81,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    14: 28.085,
    16: 32.06,
    22: 47.867,
    29: 63.546,
    34: 78.971,
    38: 87.62,
    42: 95.95,
    53: 126.904,
    74: 183.84,
    78: 195.084,
    79: 196.967,
    82: 207.2,
}


def gamma(ht_v: float) -> float:
    """The relativistic factor of an electron accelerated through ``ht_v`` volts."""
    return 1.0 + float(ht_v) / _REST_ENERGY_EV


def wavelength(ht_v: float) -> float:
    """The relativistic electron wavelength, Å."""
    return wavelength_a(float(ht_v))


# -- cross-sections -----------------------------------------------------------------


@lru_cache(maxsize=4096)
def elastic_cross_section_a2(z: int, ht_v: float, beyond_rad: float = 0.0) -> float:
    """Elastic cross-section of one atom for scattering past ``beyond_rad``, Å².

    sigma(> alpha) = 2 pi lambda^2 gamma^2 * integral of f_e(q)^2 q dq from
    alpha / lambda, with theta = lambda q in the small-angle limit. Zero past
    the integral's upper limit.
    """
    lam = wavelength(ht_v)
    q0 = max(float(beyond_rad), 0.0) / lam
    if q0 >= _Q_INTEGRAL_MAX:
        return 0.0
    q = np.geomspace(max(q0, _Q_INTEGRAL_MIN), _Q_INTEGRAL_MAX, _Q_INTEGRAL_SAMPLES)
    f = np.asarray(scattering_factor(int(z), q * q), dtype=np.float64)
    integrand = f * f * q * q  # f^2 q dq = f^2 q^2 d(ln q)
    integral = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(q))))
    return 2.0 * math.pi * lam * lam * gamma(ht_v) ** 2 * integral


def elastic_cross_section_within_a2(z: int, ht_v: float, within_rad: float) -> float:
    """Elastic cross-section for scattering inside ``within_rad``, Å²."""
    return elastic_cross_section_a2(z, ht_v) - elastic_cross_section_a2(z, ht_v, within_rad)


def inelastic_cross_section_a2(z: int, ht_v: float) -> float:
    """Lenz: the inelastic cross-section is 20 / Z of the elastic one, Å²."""
    return elastic_cross_section_a2(z, ht_v) * _LENZ_NUMERATOR / float(z)


def inelastic_angle_rad(z: int, ht_v: float) -> float:
    """Lenz's characteristic angle of the inelastic halo, radians."""
    return _LENZ_MEAN_LOSS_EV_PER_Z * float(z) / (2.0 * float(ht_v))


# -- what the specimen is made of -----------------------------------------------------

#: (Z, atoms per Å² per unit amount); the unit is the phase's own.
Composition = tuple[tuple[int, float], ...]


def composition_per_nm(density_g_cm3: float, formula: dict[int, int]) -> Composition:
    """Atoms per Å² in one nanometre of a material of this density and formula."""
    mass = sum(ATOMIC_WEIGHT[z] * n for z, n in formula.items())
    units_per_a3 = float(density_g_cm3) * _AVOGADRO / mass * 1e-24
    return tuple((int(z), units_per_a3 * n * 10.0) for z, n in sorted(formula.items()))


#: Amorphous carbon at 2.0 g/cm³: the support film, contamination.
AMORPHOUS_CARBON = composition_per_nm(2.0, {6: 1})
#: Silicon, standing in for a FIB lamella whose crystal the twin does not model.
SILICON = composition_per_nm(2.329, {14: 1})


@dataclass(frozen=True)
class Layer:
    """One crystalline layer of a stack.

    ``rotation_rad`` turns the cell's x axis away from the stage x axis.
    ``shift_a`` is a rigid in-plane translation, and ``z_a`` the layer's
    height, which only a tilt can see.
    """

    crystal: Crystal
    rotation_rad: float = 0.0
    shift_a: tuple[float, float] = (0.0, 0.0)
    z_a: float = 0.0


@dataclass(frozen=True)
class Powder:
    """A cubic polycrystal: the lattice constant and a fractional basis (Z, fx, fy, fz)."""

    a_a: float
    basis: tuple[tuple[int, float, float, float], ...]

    @property
    def composition(self) -> Composition:
        per_a3: dict[int, float] = {}
        for z, *_ in self.basis:
            per_a3[z] = per_a3.get(z, 0.0) + 1.0 / self.a_a**3
        return tuple((z, n * 10.0) for z, n in sorted(per_a3.items()))


_FCC = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))
#: Gold, fcc, a = 4.078 Å: the polycrystal of every Au sample on the twin.
GOLD = Powder(a_a=4.078, basis=tuple((79, *p) for p in _FCC))

PhaseKind = Literal["amorphous", "powder", "layers"]


@dataclass(frozen=True)
class Phase:
    """One kind of material a pixel can contain, and how much of it.

    The amount is per kind:
    - ``amorphous`` and ``powder``: nanometres of thickness;
    - ``layers``: the fraction of the area the stack covers.

    ``composition`` is atoms per Å² per unit of that amount. ``note`` says
    what the phase stands in for but does not model (a lamella's crystal),
    so a frame can report it.
    """

    key: str
    kind: PhaseKind
    composition: Composition
    layers: tuple[Layer, ...] = ()
    powder: Powder | None = None
    mosaic_rad: float = 0.0
    note: str = ""

    @staticmethod
    def stack(key: str, layers: Sequence[Layer], *, mosaic_rad: float = 0.0) -> Phase:
        counts: dict[int, float] = {}
        for layer in layers:
            area = layer.crystal.area_a2
            for z in layer.crystal.numbers:
                counts[int(z)] = counts.get(int(z), 0.0) + 1.0 / area
        return Phase(
            key=key,
            kind="layers",
            composition=tuple(sorted(counts.items())),
            layers=tuple(layers),
            mosaic_rad=float(mosaic_rad),
        )

    @staticmethod
    def amorphous(key: str, composition: Composition, *, note: str = "") -> Phase:
        return Phase(key=key, kind="amorphous", composition=composition, note=note)

    @staticmethod
    def polycrystal(key: str, powder: Powder) -> Phase:
        return Phase(key=key, kind="powder", composition=powder.composition, powder=powder)


def mu_elastic(phase: Phase, ht_v: float, beyond_rad: float = 0.0) -> float:
    """Elastic scattering per unit amount, sum of n_Z sigma_Z: the exponent of the
    unscattered fraction."""
    return sum(n * elastic_cross_section_a2(z, ht_v, beyond_rad) for z, n in phase.composition)


def mu_inelastic(phase: Phase, ht_v: float) -> float:
    return sum(n * inelastic_cross_section_a2(z, ht_v) for z, n in phase.composition)


def mean_inelastic_angle(phase: Phase, ht_v: float) -> float:
    """The halo's characteristic angle, weighted by each element's inelastic share."""
    weights = [n * inelastic_cross_section_a2(z, ht_v) for z, n in phase.composition]
    total = sum(weights)
    if total <= 0.0:
        return inelastic_angle_rad(6, ht_v)
    angles = [inelastic_angle_rad(z, ht_v) for z, _ in phase.composition]
    return sum(w * a for w, a in zip(weights, angles, strict=True)) / total


# -- kinematic reflections ------------------------------------------------------------


def tilt_matrix(alpha_rad: float, beta_rad: float) -> np.ndarray:
    """Sample frame to lab frame: alpha about x (the goniometer), then beta about y.

    The beam runs along lab z. The convention matches ``twin_raster.tilt_cosines``:
    alpha foreshortens y and beta foreshortens x.
    """
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    cb, sb = math.cos(beta_rad), math.sin(beta_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    return rx @ ry


@lru_cache(maxsize=256)
def _cell_reflections(cell_a: tuple[float, float], q_max: float) -> tuple[np.ndarray, np.ndarray]:
    lx, ly = cell_a
    hmax = math.ceil(q_max * lx)
    kmax = math.ceil(q_max * ly)
    h, k = np.meshgrid(np.arange(-hmax, hmax + 1), np.arange(-kmax, kmax + 1), indexing="ij")
    gx = (h / lx).ravel()
    gy = (k / ly).ravel()
    keep = (gx * gx + gy * gy <= q_max * q_max) & ~((h == 0) & (k == 0)).ravel()
    return gx[keep], gy[keep]


_PLANE_CACHE: dict[tuple[str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_PLANE_CACHE_MAX = 64


def _plane_factors(
    crystal: Crystal, q_max: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(gx, gy, z_planes, F_plane)``: each atomic plane's projected structure factor.

    F(g, t) = sum over planes of F_plane(g) * exp(-2 pi i t z_plane). So a
    tilt costs one small matrix product, and the expensive sum over atoms is
    done once per crystal.
    """
    key = (structure_hash(crystal), round(float(q_max), 6))
    hit = _PLANE_CACHE.get(key)
    if hit is not None:
        return hit
    gx, gy = _cell_reflections(crystal.cell_a, float(q_max))
    g2 = gx * gx + gy * gy
    positions = crystal.positions_a
    numbers = crystal.numbers
    planes = np.round(positions[:, 2] / _Z_PLANE_A).astype(np.int64)
    unique = np.unique(planes)
    factors = np.zeros((unique.size, gx.size), dtype=np.complex128)
    f_by_z = {int(z): np.asarray(scattering_factor(int(z), g2)) for z in np.unique(numbers)}
    chunk = max(1, int(4_000_000 // max(1, len(numbers))))
    for p, plane in enumerate(unique):
        members = np.flatnonzero(planes == plane)
        for z in np.unique(numbers[members]):
            atoms = members[numbers[members] == z]
            x = positions[atoms, 0]
            y = positions[atoms, 1]
            total = np.zeros(gx.size, dtype=np.complex128)
            for start in range(0, gx.size, chunk):
                sl = slice(start, start + chunk)
                phase = np.outer(gx[sl], x) + np.outer(gy[sl], y)
                total[sl] = np.exp(-2j * np.pi * phase).sum(axis=1)
            factors[p] += f_by_z[int(z)] * total
    result = (gx, gy, unique.astype(np.float64) * _Z_PLANE_A, factors)
    if len(_PLANE_CACHE) >= _PLANE_CACHE_MAX:
        _PLANE_CACHE.pop(next(iter(_PLANE_CACHE)))
    _PLANE_CACHE[key] = result
    return result


@dataclass(frozen=True)
class Reflections:
    """A phase's spots in the lab frame.

    ``q`` is the projected reciprocal vector, (n, 2), in 1/Å along the stage
    x and y axes. ``intensity`` is the fraction of the beam per unit amount,
    kinematic and before saturation.
    """

    q: np.ndarray
    intensity: np.ndarray
    mosaic_rad: float = 0.0

    @property
    def total(self) -> float:
        return float(self.intensity.sum())


def layer_reflections(
    phase: Phase, ht_v: float, tilt_rad: tuple[float, float], q_max: float
) -> Reflections:
    """The kinematic spots of a stack of layers, tilted by ``(alpha, beta)``."""
    lam = wavelength(ht_v)
    amp_scale = gamma(ht_v) * lam
    rot = tilt_matrix(*tilt_rad)
    normal = rot @ np.array([0.0, 0.0, 1.0])
    # A tilted layer's projected spots spread by up to 1/cos: reach far enough
    # in the crystal that the lab cut-off is honoured.
    stretch = 1.0 / max(abs(normal[2]), 1e-3)
    keys: dict[tuple[int, int], int] = {}
    qs: list[np.ndarray] = []
    amps: list[np.ndarray] = []
    for layer in phase.layers:
        gx, gy, z_planes, factors = _plane_factors(layer.crystal, q_max * stretch)
        c, s = math.cos(layer.rotation_rad), math.sin(layer.rotation_rad)
        sx = c * gx - s * gy
        sy = s * gx + c * gy
        lab = rot @ np.vstack([sx, sy, np.zeros_like(sx)])
        t = -lab[2] / normal[2]
        px = lab[0] + t * normal[0]
        py = lab[1] + t * normal[1]
        heights = z_planes + layer.z_a
        amplitude = (factors * np.exp(-2j * np.pi * np.outer(heights, t))).sum(axis=0)
        sh_x, sh_y = layer.shift_a
        amplitude = amplitude * np.exp(-2j * np.pi * (sx * sh_x + sy * sh_y))
        amplitude = amplitude * (amp_scale / layer.crystal.area_a2)
        keep = px * px + py * py <= q_max * q_max
        for qx, qy, a in zip(px[keep], py[keep], amplitude[keep], strict=True):
            key = (round(qx / _COINCIDENCE_Q), round(qy / _COINCIDENCE_Q))
            index = keys.get(key)
            if index is None:
                keys[key] = len(qs)
                qs.append(np.array([qx, qy]))
                amps.append(np.array([a]))
            else:
                amps[index] = amps[index] + a
    if not qs:
        return Reflections(np.zeros((0, 2)), np.zeros(0), phase.mosaic_rad)
    q = np.vstack(qs)
    intensity = np.abs(np.concatenate(amps)) ** 2
    significant = intensity > 1e-14
    return Reflections(q[significant], intensity[significant], phase.mosaic_rad)


@lru_cache(maxsize=64)
def powder_rings(powder: Powder, ht_v: float, q_max: float) -> tuple[np.ndarray, np.ndarray]:
    """``(q, intensity per nm)``: a cubic polycrystal's rings, kinematic.

    I_N = sum over (h, k, l) with h^2 + k^2 + l^2 = N of
    (gamma lambda)^2 t |F|^2 d / (2 V^2), with d = a / sqrt(N). The factor
    1/2 is what makes the sum over all rings equal the incoherent n * sigma
    of the same atoms (checked by a test).
    """
    a = powder.a_a
    nmax = math.floor((q_max * a) ** 2)
    hmax = math.ceil(math.sqrt(nmax))
    rng = np.arange(-hmax, hmax + 1)
    h, k, l = np.meshgrid(rng, rng, rng, indexing="ij")
    n = (h * h + k * k + l * l).ravel()
    sel = (n > 0) & (n <= nmax)
    h, k, l, n = h.ravel()[sel], k.ravel()[sel], l.ravel()[sel], n[sel]
    q = np.sqrt(n) / a
    amplitude = np.zeros(n.size, dtype=np.complex128)
    for z, fx, fy, fz in powder.basis:
        f = np.asarray(scattering_factor(int(z), q * q))
        amplitude += f * np.exp(2j * np.pi * (h * fx + k * fy + l * fz))
    lam = wavelength(ht_v)
    volume = a**3
    thickness_a = 10.0  # one nanometre
    per = (gamma(ht_v) * lam) ** 2 * thickness_a * np.abs(amplitude) ** 2 * (a / np.sqrt(n))
    per = per / (2.0 * volume**2)
    rings: dict[int, float] = {}
    for value, intensity in zip(n, per, strict=True):
        rings[int(value)] = rings.get(int(value), 0.0) + float(intensity)
    keys = sorted(k for k, v in rings.items() if v > 1e-12)
    return (
        np.array([math.sqrt(k) / a for k in keys]),
        np.array([rings[k] for k in keys]),
    )


# -- the amorphous and inelastic distributions ----------------------------------------

#: An illustrative a-C structure factor: two broad rings at d = 2.1 and
#: 1.18 Å, and less forward scattering. The shape is cosmetic; the area under
#: it is the element's cross-section.
_AC_RINGS = ((0.47, 0.06, 0.35), (0.85, 0.08, 0.18))
_AC_FORWARD = (0.18, 0.5)


def _amorphous_structure(q: np.ndarray) -> np.ndarray:
    s = 1.0 - _AC_FORWARD[1] * np.exp(-0.5 * (q / _AC_FORWARD[0]) ** 2)
    for q0, width, height in _AC_RINGS:
        s = s + height * np.exp(-0.5 * ((q - q0) / width) ** 2)
    return s


def amorphous_density_rad2(phase: Phase, ht_v: float, theta_rad: np.ndarray) -> np.ndarray:
    """The elastically scattered electrons' distribution per steradian, normalised to 1."""
    lam = wavelength(ht_v)
    q = np.asarray(theta_rad, dtype=np.float64) / lam
    raw = np.zeros_like(q)
    for z, n in phase.composition:
        f = np.asarray(scattering_factor(int(z), q * q))
        raw = raw + n * f * f
    raw = raw * _amorphous_structure(q)
    # Normalise on a radial grid: integral of p 2 pi theta d theta = 1.
    grid = np.geomspace(1e-6, _Q_INTEGRAL_MAX * lam, 4000)
    qg = grid / lam
    ref = np.zeros_like(qg)
    for z, n in phase.composition:
        f = np.asarray(scattering_factor(int(z), qg * qg))
        ref = ref + n * f * f
    ref = ref * _amorphous_structure(qg)
    integrand = ref * 2.0 * np.pi * grid * grid  # p 2 pi theta d theta = p 2 pi theta^2 d ln theta
    norm = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(grid))))
    return raw / norm if norm > 0 else raw


def inelastic_density_rad2(theta_e: float, theta_rad: np.ndarray) -> np.ndarray:
    """A 2-D Lorentzian of characteristic angle ``theta_e``, cut at 10 mrad, normalised."""
    theta = np.asarray(theta_rad, dtype=np.float64)
    norm = math.pi * theta_e * theta_e * math.log(1.0 + (_INELASTIC_CUTOFF_RAD / theta_e) ** 2)
    density = theta_e * theta_e / (theta * theta + theta_e * theta_e) / norm
    return np.where(theta <= _INELASTIC_CUTOFF_RAD, density, 0.0)


def _saturation(total: float) -> float:
    """The factor that maps a kinematic total T onto 1 - exp(-T), ratios kept."""
    if total <= 1e-12:
        return 1.0
    return (1.0 - math.exp(-total)) / total


# -- imaging ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Aperture:
    """The objective aperture as an angular disc in the back focal plane.

    ``None`` radius means no aperture. The acceptance is then the column's
    own, and the image shows only mass-thickness.
    """

    radius_rad: float
    center_rad: tuple[float, float] = (0.0, 0.0)

    @property
    def passes_direct_beam(self) -> bool:
        return math.hypot(*self.center_rad) < self.radius_rad


def _fraction_in_disc(theta_xy: np.ndarray, weights: np.ndarray, aperture: Aperture) -> float:
    if weights.size == 0:
        return 0.0
    dx = theta_xy[:, 0] - aperture.center_rad[0]
    dy = theta_xy[:, 1] - aperture.center_rad[1]
    inside = dx * dx + dy * dy <= aperture.radius_rad**2
    return float(weights[inside].sum())


def scattered_fraction_in_aperture(
    phase: Phase, ht_v: float, tilt_rad: tuple[float, float], aperture: Aperture
) -> float:
    """What share of this phase's elastic scattering the aperture passes."""
    lam = wavelength(ht_v)
    if phase.kind == "layers":
        q_max = (math.hypot(*aperture.center_rad) + aperture.radius_rad) / lam + 0.05
        spots = layer_reflections(phase, ht_v, tilt_rad, q_max)
        full = layer_reflections(phase, ht_v, tilt_rad, max(q_max, 3.0))
        total = full.total
        if total <= 0.0:
            return 0.0
        return _fraction_in_disc(spots.q * lam, spots.intensity, aperture) / total
    if phase.kind == "powder":
        assert phase.powder is not None
        q, per = powder_rings(phase.powder, float(ht_v), 3.0)
        total = float(per.sum())
        if total <= 0.0:
            return 0.0
        theta = q * lam
        # A thin ring's share inside an off-axis disc: the arc's angular fraction.
        c = math.hypot(*aperture.center_rad)
        r = aperture.radius_rad
        share = np.zeros_like(theta)
        for i, rho in enumerate(theta):
            if c < 1e-15:
                share[i] = 1.0 if rho <= r else 0.0
            elif rho <= r - c:
                share[i] = 1.0
            elif rho >= r + c or rho <= c - r:
                share[i] = 0.0
            else:
                cos_half = (rho * rho + c * c - r * r) / (2.0 * rho * c)
                share[i] = math.acos(max(-1.0, min(1.0, cos_half))) / math.pi
        return float((per * share).sum() / total)
    # Amorphous: integrate the normalised density over the disc on a polar grid.
    c = math.hypot(*aperture.center_rad)
    if c < 1e-15:
        within = sum(
            n * elastic_cross_section_within_a2(z, ht_v, aperture.radius_rad)
            for z, n in phase.composition
        )
        total = mu_elastic(phase, ht_v)
        return within / total if total > 0 else 0.0
    rho = np.linspace(0.0, aperture.radius_rad, 64)[1:]
    phi = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    rr, pp = np.meshgrid(rho, phi, indexing="ij")
    x = aperture.center_rad[0] + rr * np.cos(pp)
    y = aperture.center_rad[1] + rr * np.sin(pp)
    density = amorphous_density_rad2(phase, ht_v, np.hypot(x, y))
    d_rho = rho[1] - rho[0] if rho.size > 1 else aperture.radius_rad
    return float((density * rr).sum() * d_rho * (2.0 * np.pi / phi.size))


def transmitted_image(
    maps: Sequence[tuple[Phase, np.ndarray]],
    opaque: np.ndarray,
    *,
    ht_v: float,
    tilt_rad: tuple[float, float],
    aperture: Aperture,
) -> np.ndarray:
    """The fraction of the incident beam each pixel sends through the aperture.

    Bright field (the aperture holds the direct beam): the unscattered
    exp(-mu) plus the scattering that falls inside. Dark field: only the
    scattering inside, so a crystal lights where its reflection passes.
    Inelastic electrons stay inside any bright-field aperture, because their
    halo is ~0.1 mrad, and are counted with the unscattered.
    """
    shape = opaque.shape
    mu = np.zeros(shape, dtype=np.float64)
    inside = np.zeros(shape, dtype=np.float64)
    for phase, amount in maps:
        m = mu_elastic(phase, ht_v)
        if m <= 0.0:
            continue
        mu = mu + amount * m
        inside = inside + amount * m * scattered_fraction_in_aperture(
            phase, ht_v, tilt_rad, aperture
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        per_mu = np.where(mu > 1e-12, -np.expm1(-mu) / mu, 1.0)
    scattered_in = inside * per_mu
    if aperture.passes_direct_beam:
        image = np.exp(-mu) + scattered_in
    else:
        image = scattered_in
    return image * (1.0 - np.clip(opaque, 0.0, 1.0))


# -- diffraction ----------------------------------------------------------------------


@dataclass(frozen=True)
class PatternGeometry:
    """Where angles land on the camera.

    ``pixel_rad`` is the true angle per pixel (the camera length's own
    calibration error included). ``matrix`` maps the stage frame's (x, y)
    onto (column, row) before ``rotation_rad``, the same handedness the
    image has. ``center_px`` is where the direct beam lands, as
    (column, row).
    """

    shape: tuple[int, int]
    pixel_rad: float
    center_px: tuple[float, float]
    matrix: tuple[tuple[float, float], tuple[float, float]] = ((1.0, 0.0), (0.0, 1.0))
    rotation_rad: float = 0.0

    def to_pixels(self, theta_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = np.array(self.matrix, dtype=np.float64)
        c, s = math.cos(self.rotation_rad), math.sin(self.rotation_rad)
        rot = np.array([[c, -s], [s, c]])
        uv = (rot @ m @ theta_xy.T) / self.pixel_rad
        return uv[0] + self.center_px[0], uv[1] + self.center_px[1]

    @property
    def max_theta_rad(self) -> float:
        rows, cols = self.shape
        cx, cy = self.center_px
        corners = [(0.0, 0.0), (cols, 0.0), (0.0, rows), (cols, rows)]
        return max(math.hypot(x - cx, y - cy) for x, y in corners) * self.pixel_rad


@dataclass(frozen=True)
class Contribution:
    """One phase inside the selected area: the share of the selected area it covers,
    and its mean amount there."""

    phase: Phase
    coverage: float
    amount: float


@dataclass(frozen=True)
class Spots:
    """Spots worked out elsewhere: a 3D crystal's dynamical beams (``adapters.twin_saed``).

    ``theta`` is where each lands, ``(n, 2)`` radians along the stage x and y axes from the
    direct beam; ``weight`` the share of the incident beam in it, already summed over the
    selected area; ``spread_rad`` how far its place wanders over that area, a width added to
    the illumination's. ``inelastic_share`` of every spot has lost energy on the way and is
    spread about it as a Lorentzian halo of characteristic angle ``inelastic_angle_rad`` (for a
    crystal, its valence losses': ``twin_saed.energy_loss``): an electron that excites a
    plasmon is still diffracted, so an unfiltered pattern keeps it in the spots, a little
    blurred.
    """

    theta: np.ndarray
    weight: np.ndarray
    spread_rad: np.ndarray
    inelastic_share: float = 0.0
    inelastic_angle_rad: float = 0.0


@dataclass(frozen=True)
class BeamStop:
    """The beam stop's shadow on the camera, in camera pixels (provisional geometry).

    A rod enters from the right edge along the row through the centre.
    ``inserted``: it ends in a disc over the direct beam. ``half``: it stops
    short of the centre.
    """

    position: str = "retracted"
    rod_half_width_px: float = 14.0
    disc_radius_px: float = 26.0
    half_gap_px: float = 120.0


def _splat(
    canvas: np.ndarray,
    cols: np.ndarray,
    rows: np.ndarray,
    weights: np.ndarray,
    sigma_r: np.ndarray,
    sigma_t: np.ndarray,
    angle: np.ndarray,
) -> None:
    """Add normalised anisotropic Gaussians at sub-pixel positions."""
    if weights.size == 0:
        return
    height, width = canvas.shape
    half = int(min(30, max(1, math.ceil(4.0 * float(max(sigma_r.max(), sigma_t.max()))))))
    offsets = np.arange(-half, half + 1)
    ox, oy = np.meshgrid(offsets, offsets)
    ox = ox.ravel()
    oy = oy.ravel()
    ci = np.floor(cols).astype(np.int64)
    ri = np.floor(rows).astype(np.int64)
    batch = max(1, 2_000_000 // ox.size)
    for start in range(0, weights.size, batch):
        sl = slice(start, start + batch)
        cc = ci[sl, None] + ox[None, :]
        rr = ri[sl, None] + oy[None, :]
        dx = cc + 0.5 - cols[sl, None]
        dy = rr + 0.5 - rows[sl, None]
        ca = np.cos(angle[sl])[:, None]
        sa = np.sin(angle[sl])[:, None]
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        kernel = np.exp(
            -0.5 * ((u / sigma_r[sl, None]) ** 2 + (v / sigma_t[sl, None]) ** 2)
        )
        norm = kernel.sum(axis=1, keepdims=True)
        kernel = kernel / np.where(norm > 0, norm, 1.0) * weights[sl, None]
        inside = (cc >= 0) & (cc < width) & (rr >= 0) & (rr < height)
        np.add.at(canvas, (rr[inside], cc[inside]), kernel[inside])


def saed_pattern(
    contributions: Sequence[Contribution],
    unscattered: float,
    *,
    ht_v: float,
    tilt_rad: tuple[float, float],
    geometry: PatternGeometry,
    spot_sigma_rad: float,
    beam_stop: BeamStop | None = None,
    spots: Spots | None = None,
    diffuse: np.ndarray | None = None,
) -> np.ndarray:
    """The fraction of the incident beam on each camera pixel.

    ``unscattered`` is the direct beam's share, averaged over the selected
    area. Opaque or shadowed area sends nothing, so the total is below 1
    wherever the selected area is not all specimen.

    ``spots`` and ``diffuse`` are what a 3D crystal sends, worked out by its
    Bloch waves (``adapters.twin_saed``): its beams, the direct one among
    them, and a share of the beam on each pixel (its thermal diffuse
    scattering, Kikuchi lines and inelastic halo). They go under the beam
    stop with the rest.
    """
    rows, cols = geometry.shape
    canvas = np.zeros((rows, cols), dtype=np.float64)
    lam = wavelength(ht_v)
    pixel = geometry.pixel_rad
    q_max = geometry.max_theta_rad / lam + 0.05
    yy, xx = np.mgrid[0:rows, 0:cols]
    radius_rad = np.hypot(xx + 0.5 - geometry.center_px[0], yy + 0.5 - geometry.center_px[1])
    radius_rad = radius_rad * pixel
    pixel_area = pixel * pixel
    spot_px = max(spot_sigma_rad / pixel, 0.35)

    spot_q: list[np.ndarray] = []
    spot_w: list[np.ndarray] = []
    spot_mosaic: list[np.ndarray] = []
    for item in contributions:
        if item.coverage <= 0.0 or item.amount <= 0.0:
            continue
        phase = item.phase
        mu_in = item.amount * mu_inelastic(phase, ht_v)
        if mu_in > 0.0:
            halo = -math.expm1(-mu_in) * item.coverage
            theta_e = mean_inelastic_angle(phase, ht_v)
            canvas += halo * inelastic_density_rad2(theta_e, radius_rad) * pixel_area
        if phase.kind == "layers":
            full = layer_reflections(phase, ht_v, tilt_rad, max(q_max, 3.0))
            scale = _saturation(item.amount * full.total)
            seen = layer_reflections(phase, ht_v, tilt_rad, q_max)
            spot_q.append(seen.q)
            spot_w.append(seen.intensity * item.amount * scale * item.coverage)
            spot_mosaic.append(np.full(seen.intensity.size, phase.mosaic_rad))
        elif phase.kind == "powder":
            assert phase.powder is not None
            q, per = powder_rings(phase.powder, float(ht_v), max(q_max, 3.0))
            scale = _saturation(item.amount * float(per.sum()))
            sigma = max(spot_sigma_rad, 0.5 * pixel)
            for q_ring, intensity in zip(q, per, strict=True):
                theta0 = q_ring * lam
                if theta0 > geometry.max_theta_rad + 4 * sigma:
                    continue
                weight = intensity * item.amount * scale * item.coverage
                profile = np.exp(-0.5 * ((radius_rad - theta0) / sigma) ** 2)
                profile /= math.sqrt(2.0 * math.pi) * sigma * 2.0 * math.pi * theta0
                canvas += weight * profile * pixel_area
        else:
            elastic = -math.expm1(-item.amount * mu_elastic(phase, ht_v)) * item.coverage
            canvas += elastic * amorphous_density_rad2(phase, ht_v, radius_rad) * pixel_area

    if spot_q:
        q = np.vstack(spot_q)
        weights = np.concatenate(spot_w)
        mosaic = np.concatenate(spot_mosaic)
        theta = q * lam
        px_c, px_r = geometry.to_pixels(theta)
        magnitude = np.hypot(theta[:, 0], theta[:, 1])
        sigma_t = np.hypot(spot_px, magnitude * mosaic / pixel)
        # The tangential direction on the camera is perpendicular to the
        # radius from the centre there.
        angle = np.arctan2(px_r - geometry.center_px[1], px_c - geometry.center_px[0])
        _splat(
            canvas, px_c, px_r, weights, np.full(weights.size, spot_px), sigma_t, angle
        )
    if unscattered > 0.0:
        _splat(
            canvas,
            np.array([geometry.center_px[0]]),
            np.array([geometry.center_px[1]]),
            np.array([float(unscattered)]),
            np.array([spot_px]),
            np.array([spot_px]),
            np.array([0.0]),
        )
    if spots is not None and spots.weight.size:
        px_c, px_r = geometry.to_pixels(np.asarray(spots.theta, dtype=np.float64))
        sigma = np.hypot(spot_px, np.asarray(spots.spread_rad, dtype=np.float64) / pixel)
        sharp = np.zeros_like(canvas)
        _splat(sharp, px_c, px_r, np.asarray(spots.weight, dtype=np.float64), sigma, sigma,
               np.zeros(spots.weight.size))  # fmt: skip
        share = float(spots.inelastic_share)
        if share > 0.0 and spots.inelastic_angle_rad > 0.0:
            # Each spot's own halo: the spots convolved with the losses' halo, on the FFT's
            # grid. Rolled off smoothly past the cut instead of at it: a step at 10 mrad about
            # every strong spot is a ring no column shows.
            kernel = _halo_kernel(rows, cols, pixel, float(spots.inelastic_angle_rad))
            spread = np.fft.irfft2(np.fft.rfft2(sharp) * np.fft.rfft2(kernel), s=sharp.shape)
            sharp = (1.0 - share) * sharp + share * np.clip(spread, 0.0, None)
        canvas += sharp
    if diffuse is not None:
        canvas += diffuse
    if beam_stop is not None and beam_stop.position != "retracted":
        canvas *= 1.0 - beam_stop_mask(geometry, beam_stop)
    return canvas


#: Within this many pixels of its centre a spot's halo is each pixel's mean over a grid of
#: ``_HALO_SUBSAMPLE`` points a side, not its value at the pixel's centre: a crystal's halo
#: (0.045 mrad for SrTiO3 at 300 kV) is narrower than a FluCam pixel (0.15 mrad at D 340 mm),
#: where the centre's value is 2.3 times the pixel's mean. Past it the centre's value is within
#: 0.5 % of the mean.
_HALO_NEAR_PX = 6
_HALO_SUBSAMPLE = 8


def _halo_kernel(rows: int, cols: int, pixel_rad: float, theta_e: float) -> np.ndarray:
    """A Lorentzian halo of characteristic angle ``theta_e``, rolled off past the cut, on the
    FFT's grid of a ``rows`` x ``cols`` canvas of ``pixel_rad`` pixels, summing to one."""
    theta_e2 = theta_e * theta_e

    def halo(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        theta2 = (dx * dx + dy * dy) * pixel_rad * pixel_rad
        return theta_e2 / (theta2 + theta_e2) * np.exp(-theta2 / _INELASTIC_CUTOFF_RAD**2)

    dy = np.fft.fftfreq(rows, 1.0 / rows)[:, None]
    dx = np.fft.fftfreq(cols, 1.0 / cols)[None, :]
    kernel = halo(dx, dy)
    near = np.arange(-_HALO_NEAR_PX, _HALO_NEAR_PX + 1)
    if 2 * _HALO_NEAR_PX + 1 <= min(rows, cols):
        sub = (np.arange(_HALO_SUBSAMPLE) + 0.5) / _HALO_SUBSAMPLE - 0.5
        fine = (near[:, None] + sub[None, :]).reshape(-1)
        block = halo(fine[None, :], fine[:, None]).reshape(
            near.size, _HALO_SUBSAMPLE, near.size, _HALO_SUBSAMPLE
        )
        kernel[np.ix_(near % rows, near % cols)] = block.mean(axis=(1, 3))
    return kernel / max(float(kernel.sum()), 1e-300)


def beam_stop_mask(geometry: PatternGeometry, stop: BeamStop) -> np.ndarray:
    """1 where the beam stop shadows the camera."""
    rows, cols = geometry.shape
    yy, xx = np.mgrid[0:rows, 0:cols]
    cx, cy = geometry.center_px
    end = cx if stop.position == "inserted" else cx + stop.half_gap_px
    rod = (np.abs(yy + 0.5 - cy) <= stop.rod_half_width_px) & (xx + 0.5 >= end)
    mask = rod.astype(np.float64)
    if stop.position == "inserted":
        disc = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) <= stop.disc_radius_px
        mask = np.maximum(mask, disc.astype(np.float64))
    return mask


# -- the camera ------------------------------------------------------------------------


def gaussian_blur(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """A circular Gaussian blur by FFT. Identity at sigma 0; it wraps at the
    edges, which a camera's point spread does not, so callers pad when that
    matters."""
    if sigma_px <= 0.0:
        return image
    rows, cols = image.shape
    fy = np.fft.fftfreq(rows)[:, None]
    fx = np.fft.rfftfreq(cols)[None, :]
    transfer = np.exp(-2.0 * (np.pi * sigma_px) ** 2 * (fx * fx + fy * fy))
    return np.fft.irfft2(np.fft.rfft2(image) * transfer, s=image.shape)


DisplayMode = Literal["natural", "high_contrast", "manual"]


def display_view(
    counts: np.ndarray,
    mode: DisplayMode = "natural",
    *,
    levels: tuple[float, float] | None = None,
    saturation_counts: float | None = None,
) -> np.ndarray:
    """An 8-bit rendering of a camera frame, named after the FluCam viewer's modes.

    For an operator's eye and an agent's rehearsal, never for a measurement:
    - ``natural`` is linear from zero to the frame's maximum (or the camera's
      saturation), so faint signal clips to zero;
    - ``high_contrast`` stretches the 1st to the 99.5th percentile through a
      square root;
    - ``manual`` takes explicit black and white levels.
    """
    data = np.asarray(counts, dtype=np.float64)
    if mode == "manual":
        if levels is None:
            raise ValueError("display mode 'manual' needs levels=(black, white)")
        black, white = levels
        scaled = (data - black) / max(white - black, 1e-12)
    elif mode == "high_contrast":
        black, white = np.percentile(data, (1.0, 99.5))
        scaled = np.sqrt(np.clip((data - black) / max(white - black, 1e-12), 0.0, 1.0))
    else:
        white = float(saturation_counts) if saturation_counts else float(data.max())
        scaled = data / max(white, 1e-12)
    return np.clip(np.round(np.clip(scaled, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


__all__ = [
    "AMORPHOUS_CARBON",
    "ATOMIC_WEIGHT",
    "GOLD",
    "SILICON",
    "Aperture",
    "BeamStop",
    "Composition",
    "Contribution",
    "Layer",
    "PatternGeometry",
    "Phase",
    "Powder",
    "Reflections",
    "Spots",
    "amorphous_density_rad2",
    "beam_stop_mask",
    "composition_per_nm",
    "display_view",
    "elastic_cross_section_a2",
    "elastic_cross_section_within_a2",
    "gamma",
    "gaussian_blur",
    "inelastic_angle_rad",
    "inelastic_cross_section_a2",
    "inelastic_density_rad2",
    "layer_reflections",
    "mean_inelastic_angle",
    "mu_elastic",
    "mu_inelastic",
    "powder_rings",
    "saed_pattern",
    "scattered_fraction_in_aperture",
    "tilt_matrix",
    "transmitted_image",
    "wavelength",
]
