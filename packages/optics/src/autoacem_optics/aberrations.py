"""Low-order axial aberrations and the aberrated STEM probe PSF.

Implemented from the standard published electron-optics formulas — the
CEOS/Krivanek low-order coefficient series in the complex-angle notation of
Uhlemann & Haider (Ultramicroscopy 72, 1998). nionswift-usim (GPL-3.0) was
studied as an *architectural* reference for simulated-microscope design, but
no code here is derived from it; this module is original, MIT-licensed, and
written from the textbook formulas below.

Convention (stated once, used everywhere)
-----------------------------------------
Let ``omega = omega_x + i*omega_y`` be the complex scattering semi-angle in
radians and ``conj()`` complex conjugation. The aberration function chi, in
radians of phase, truncated to the CEOS low-order tier that automation may
touch, is::

    chi(omega) = (2*pi/lambda) * Re[  (1/2) * C1 * omega * conj(omega)
                                    + (1/2) * A1 * conj(omega)**2
                                    +         B2 * omega**2 * conj(omega)
                                    + (1/3) * A2 * conj(omega)**3
                                    + (1/4) * C3 * (omega * conj(omega))**2
                                    + (1/6) * C5 * (omega * conj(omega))**3 ]

with all coefficients in meters:

- ``C1``  (real)    defocus; positive = overfocus, matching the twin's and
  AutoScript's defocus sign convention.
- ``A1``  (complex) two-fold astigmatism. ``|A1|`` is the magnitude and the
  elongation azimuth of the blur is ``arg(A1)/2`` (the local defocus along
  direction phi is ``C1 + |A1|*cos(2*phi - arg(A1))``).
- ``B2``  (complex) axial coma; the comet tail points along ``-arg(B2)``.
- ``A2``  (complex) three-fold astigmatism.
- ``C3``  (real)    spherical aberration.
- ``C5``  (real)    fifth-order spherical aberration.

Complex coefficients encode magnitude + azimuth exactly as CEOS does; the
flat control names ("A1.x"/"A1.y" = real/imag part, meters) are the
Cartesian split our future CeosAdapter will speak.

Probe formation
---------------
The probe wavefunction is the aperture-masked aberrated plane wave summed
over the probe-forming aperture::

    psi(r) = IFFT[ A(omega) * exp(-i * chi(omega + tau)) ]

where ``A`` is the hard circular aperture (semi-angle ``aperture_rad``,
centered), ``tau`` is the beam tilt, and the FFT frequency grid for the
requested real-space sampling maps ``omega = wavelength * f``. Beam tilt
enters *exactly* as the argument shift ``omega -> omega + tau`` of the
wavefront, with the aperture fixed — the standard tilt-transfer construction:
a pure-C1 probe displaces by ``C1 * tau``, and B2/A2 acquire the classic
tilt-induced C1/A1 couplings that tableau-based tuning algorithms exploit.

Sampling-regime note: the FFT grid resolves angles only up to
``wavelength/(2*pixel_size)``. For the aperture to fit inside the band the
caller must have ``wavelength >= 2 * pixel_size * aperture_rad``. In the
geometric-optics regime (aberration phases >> 2*pi) the blur shape is
wavelength-independent — the ray displacement is ``grad_omega W(omega)`` for
the path-length function ``W = chi * lambda / (2*pi)`` — so a caller with
coarse pixels may evaluate at an inflated *sampling* wavelength: aberration
blur is unchanged while the (physically negligible at that sampling)
aperture-diffraction floor is inflated to pixel scale. The digital twin uses
exactly this to fold its pixel-blur floor into the aperture.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

# CODATA 2018 exact/defined values.
_PLANCK_J_S = 6.62607015e-34
_ELECTRON_MASS_KG = 9.1093837015e-31
_ELEMENTARY_CHARGE_C = 1.602176634e-19
_LIGHT_SPEED_M_S = 299792458.0

#: Flat control names of the low-order tier, CEOS nomenclature. ".x"/".y"
#: are the real/imaginary Cartesian parts of the complex coefficients.
CONTROL_NAMES: tuple[str, ...] = ("C1", "A1.x", "A1.y", "B2.x", "B2.y", "A2.x", "A2.y")


def wavelength_m(ht_v: float) -> float:
    """Relativistic electron wavelength (meters) for an accelerating voltage.

    lambda = h / sqrt(2*m0*e*V * (1 + e*V / (2*m0*c^2)));
    wavelength_m(200e3) ~= 2.508 pm.
    """
    ht_v = float(ht_v)
    if ht_v <= 0.0:
        raise ValueError(f"accelerating voltage must be positive, got {ht_v} V")
    rest_energy_j = _ELECTRON_MASS_KG * _LIGHT_SPEED_M_S**2
    kinetic_j = _ELEMENTARY_CHARGE_C * ht_v
    momentum = math.sqrt(
        2.0 * _ELECTRON_MASS_KG * kinetic_j * (1.0 + kinetic_j / (2.0 * rest_energy_j))
    )
    return _PLANCK_J_S / momentum


@dataclass(frozen=True)
class Aberrations:
    """Low-order axial aberration coefficients, CEOS nomenclature, meters.

    Complex values encode magnitude + azimuth (see module docstring). ``C1``
    is real: positive = overfocus, identical to the twin's defocus.
    """

    c1_m: float = 0.0
    a1_m: complex = 0j
    b2_m: complex = 0j
    a2_m: complex = 0j
    #: Round residuals that shape the probe's tails on a corrected column —
    #: twin state, deliberately absent from CONTROL_NAMES (automation stays
    #: low-order). Metres; enter chi as C3/4 |w|^4 and C5/6 |w|^6.
    c3_m: float = 0.0
    c5_m: float = 0.0
    #: The corrector's third and fourth orders, which no control drives: a corrector's state
    #: carries them (the twin's, DESIGN §3.35), and they shape a probe once the low orders
    #: are tuned. Zero, they change nothing.
    s3_m: complex = 0j
    a3_m: complex = 0j
    b4_m: complex = 0j
    d4_m: complex = 0j
    a4_m: complex = 0j

    @property
    def high_orders(self) -> tuple[complex, complex, complex, complex, complex]:
        """``(S3, A3, B4, D4, A4)``: for a cache key, or to ask whether there are any."""
        return (self.s3_m, self.a3_m, self.b4_m, self.d4_m, self.a4_m)

    @classmethod
    def from_controls(cls, controls: Mapping[str, float]) -> Aberrations:
        """Build from a flat control dict using the CEOS names (meters).

        Missing names default to 0; unknown names raise ValueError.
        """
        unknown = set(controls) - set(CONTROL_NAMES)
        if unknown:
            raise ValueError(
                f"unknown aberration control name(s) {sorted(unknown)}; "
                f"known: {list(CONTROL_NAMES)}"
            )
        value = {name: float(controls.get(name, 0.0)) for name in CONTROL_NAMES}
        return cls(
            c1_m=value["C1"],
            a1_m=complex(value["A1.x"], value["A1.y"]),
            b2_m=complex(value["B2.x"], value["B2.y"]),
            a2_m=complex(value["A2.x"], value["A2.y"]),
        )

    def to_controls(self) -> dict[str, float]:
        """Flat control dict with the CEOS names (meters)."""
        return {
            "C1": float(self.c1_m),
            "A1.x": self.a1_m.real,
            "A1.y": self.a1_m.imag,
            "B2.x": self.b2_m.real,
            "B2.y": self.b2_m.imag,
            "A2.x": self.a2_m.real,
            "A2.y": self.a2_m.imag,
        }


def chi(
    omega_x: np.ndarray | float,
    omega_y: np.ndarray | float,
    ab: Aberrations,
    wavelength_m: float,
) -> np.ndarray:
    """Aberration phase chi (radians) at scattering semi-angle(s) omega.

    The exact formula is the module-docstring convention:
    chi = (2*pi/lambda) * Re[ C1/2 * w*conj(w) + A1/2 * conj(w)^2
                              + B2 * w^2*conj(w) + A2/3 * conj(w)^3
                              + C3/4 * (w*conj(w))^2 + C5/6 * (w*conj(w))^3
                              + S3 * w^3*conj(w) + A3/4 * conj(w)^4
                              + B4 * w^3*conj(w)^2 + D4 * w^4*conj(w) + A4/5 * conj(w)^5 ].

    The last line is the corrector's third and fourth orders in the same (Uhlemann-Haider)
    notation; it is skipped when they are all zero, so a low-order probe is bit for bit
    what it was.
    """
    w = np.asarray(omega_x, dtype=np.float64) + 1j * np.asarray(omega_y, dtype=np.float64)
    wc = np.conj(w)
    ww = w * wc
    series = (
        0.5 * ab.c1_m * ww
        + 0.5 * ab.a1_m * wc**2
        + ab.b2_m * (w**2 * wc)
        + (ab.a2_m / 3.0) * wc**3
        + 0.25 * ab.c3_m * ww**2
        + (ab.c5_m / 6.0) * ww**3
    )
    if ab.s3_m or ab.a3_m or ab.b4_m or ab.d4_m or ab.a4_m:
        series = series + (
            ab.s3_m * (w**3 * wc)
            + (ab.a3_m / 4.0) * wc**4
            + ab.b4_m * (w**3 * wc**2)
            + ab.d4_m * (w**4 * wc)
            + (ab.a4_m / 5.0) * wc**5
        )
    return (2.0 * np.pi / float(wavelength_m)) * np.real(series)


def rotate_aberrations(ab: Aberrations, theta_rad: float) -> Aberrations:
    """The same probe, described in a coordinate frame turned by ``theta`` (CCW).

    Rotating the frame by +theta sends omega to omega*exp(-i theta); the
    CEOS terms pick up phases by their azimuthal order: A1 (in conj(w)^2)
    exp(-2i theta), B2 (in w^2 conj(w)) exp(+i theta), A2 (in conj(w)^3)
    exp(-3i theta). Round terms are unchanged. A term in w^m conj(w)^n picks up
    exp(i (m - n) theta) in general, which gives the higher orders theirs. The twin uses
    this to render a turned crystal in the crystal's own frame under the microscope's probe.
    """
    theta = float(theta_rad)
    if theta == 0.0:
        return ab
    return Aberrations(
        c1_m=ab.c1_m,
        a1_m=ab.a1_m * cmath.exp(-2j * theta),
        b2_m=ab.b2_m * cmath.exp(1j * theta),
        a2_m=ab.a2_m * cmath.exp(-3j * theta),
        c3_m=ab.c3_m,
        c5_m=ab.c5_m,
        s3_m=ab.s3_m * cmath.exp(2j * theta),
        a3_m=ab.a3_m * cmath.exp(-4j * theta),
        b4_m=ab.b4_m * cmath.exp(1j * theta),
        d4_m=ab.d4_m * cmath.exp(3j * theta),
        a4_m=ab.a4_m * cmath.exp(-5j * theta),
    )


def probe_psf(
    ab: Aberrations,
    *,
    wavelength_m: float,
    aperture_rad: float,
    pixel_size_m: float,
    size_px: int,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Aberrated probe intensity PSF on a ``size_px`` square real-space grid.

    The aperture-masked wavefront ``exp(-i*chi)`` is evaluated on the FFT
    frequency grid of the requested sampling (``omega = wavelength * f``,
    rows = y, columns = x, matching the twin's image orientation); beam tilt
    enters exactly as the wavefront argument shift ``omega -> omega + tau``
    with the aperture fixed. Returns |IFFT|^2 normalized to sum 1 and
    fftshifted so the unaberrated probe peaks at (size_px//2, size_px//2).

    The caller must satisfy ``wavelength >= 2*pixel_size*aperture_rad`` so
    the aperture fits the frequency band (see the module docstring's
    sampling-regime note).
    """
    if size_px < 2:
        raise ValueError(f"size_px must be >= 2, got {size_px}")
    if aperture_rad <= 0.0 or pixel_size_m <= 0.0 or wavelength_m <= 0.0:
        raise ValueError("wavelength_m, aperture_rad and pixel_size_m must be positive")
    if float(wavelength_m) < 2.0 * float(pixel_size_m) * float(aperture_rad):
        raise ValueError(
            "aperture edge lies outside the frequency band of this sampling "
            "(need wavelength_m >= 2 * pixel_size_m * aperture_rad); evaluate "
            "at an inflated sampling wavelength — see the module docstring"
        )
    freq = np.fft.fftfreq(size_px, d=float(pixel_size_m))
    wx = float(wavelength_m) * freq[None, :]
    wy = float(wavelength_m) * freq[:, None]
    inside = (wx**2 + wy**2) <= float(aperture_rad) ** 2
    phase = chi(wx + float(tilt_rad[0]), wy + float(tilt_rad[1]), ab, wavelength_m)
    wave = np.where(inside, np.exp(-1j * phase), 0.0)
    psf = np.abs(np.fft.ifft2(wave)) ** 2
    psf /= psf.sum()
    return np.fft.fftshift(psf)


__all__ = [
    "CONTROL_NAMES",
    "Aberrations",
    "chi",
    "probe_psf",
    "rotate_aberrations",
    "wavelength_m",
]
