"""Physical-wavelength intensity kernels for a projected-specimen renderer.

The fine grid resolves the intensity bandwidth (pitch <= lambda / (4 alpha)).
An odd integer quadrature integrates it onto specimen pixels without shifting
the origin. Coarse scan pixels never change the electron wavelength. Support
is an explicit, convergible approximation; memory limits refuse a request
instead of silently shrinking a highly defocused probe.
"""

from __future__ import annotations

import math

import numpy as np

from .aberrations import Aberrations, chi, wavelength_m
from .wave.coherence import defocus_spread


def physical_probe_kernel(
    aberrations: Aberrations,
    *,
    ht_v: float,
    aperture_rad: float,
    pixel_size_m: float,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
    source_fwhm_m: float = 0.0,
    defocus_sigma_m: float = 0.0,
    defocus_points: int = 1,
    tail_radii: float = 12.0,
    sampling_factor: float = 1.0,
    max_grid_px: int = 2049,
    support_radius_m: float | None = None,
) -> np.ndarray:
    """Odd, centred, unit-sum kernel; SI units, physical aperture, phase-only tilt.

    ``tail_radii`` adds that many lambda/alpha lengths outside the geometric
    ray bound. ``sampling_factor`` refines the intensity Nyquist pitch. The
    caller must check convergence for its aberration range. As in the shared
    coherence kernel, defocus_points=1 explicitly selects a coherent probe.
    Finite source size is included here, BEFORE coarse-pixel integration.
    """
    for name, value in (
        ("ht_v", ht_v),
        ("aperture_rad", aperture_rad),
        ("pixel_size_m", pixel_size_m),
        ("tail_radii", tail_radii),
        ("sampling_factor", sampling_factor),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if sampling_factor < 1 or max_grid_px < 3:
        raise ValueError("sampling_factor must be >= 1 and max_grid_px >= 3")
    if not math.isfinite(source_fwhm_m) or source_fwhm_m < 0:
        raise ValueError("source_fwhm_m must be nonnegative and finite")
    if not all(
        math.isfinite(v)
        for v in (
            *aberrations.to_controls().values(),
            aberrations.c3_m,
            aberrations.c5_m,
            *(part for term in aberrations.high_orders for part in (term.real, term.imag)),
            *tilt_rad,
        )
    ):
        raise ValueError("aberrations and tilt must be finite")
    spread = defocus_spread(defocus_sigma_m, defocus_points, ht_v=ht_v, aperture_rad=aperture_rad)
    lam = wavelength_m(ht_v)
    alpha = aperture_rad + math.hypot(*tilt_rad)
    c1 = max(abs(aberrations.c1_m + d) for d in spread.defocus_offsets_m)
    # Upper bound on |grad(OPD)| over the shifted aperture. This includes
    # the centroid shift of coma/tilt, not just the probe's diameter.
    radius = (
        (c1 + abs(aberrations.a1_m)) * alpha
        + (3 * abs(aberrations.b2_m) + abs(aberrations.a2_m)) * alpha**2
        + abs(aberrations.c3_m) * alpha**3
        + abs(aberrations.c5_m) * alpha**5
        + (4 * abs(aberrations.s3_m) + abs(aberrations.a3_m)) * alpha**3
        + (5 * abs(aberrations.b4_m) + 5 * abs(aberrations.d4_m) + abs(aberrations.a4_m))
        * alpha**4
        + tail_radii * lam / aperture_rad
        + 4 * source_fwhm_m / math.sqrt(8 * math.log(2))
    )
    if support_radius_m is not None:
        if not math.isfinite(support_radius_m) or support_radius_m < radius:
            raise ValueError(f"support_radius_m must cover the {radius:.6g} m ray-and-tail bound")
        radius = support_radius_m
    if radius < pixel_size_m / 2:
        # The ENTIRE declared finite support lies inside the central raster
        # bin. Integrating it gives one exactly; do not allocate a huge fine
        # grid just to represent empty portions of a micron-sized pixel.
        unresolved = np.ones((1, 1))
        unresolved.setflags(write=False)
        return unresolved
    size = max(3, 2 * math.ceil(radius / pixel_size_m) + 1)
    fine_limit = lam / (4 * aperture_rad * sampling_factor)
    factor = max(1, math.ceil(pixel_size_m / fine_limit))
    factor += 1 - factor % 2  # odd bins around the same central pixel
    fine_size = size * factor
    if fine_size > max_grid_px:
        raise ValueError(
            f"physical probe needs {fine_size} x {fine_size} fine pixels, "
            f"past max_grid_px={max_grid_px}; reduce the aberration excursion "
            "or explicitly raise the memory bound"
        )
    fine_px = pixel_size_m / factor
    # Prepare only the illuminated pupil once. Chromatic nodes differ solely
    # in C1, and source convolution is linear, so it can follow their mixture.
    # This avoids recomputing the full aberration polynomial outside the pupil
    # and doing two source-blur FFTs for every quadrature node.
    freq = np.fft.fftfreq(fine_size, d=fine_px)
    omega = lam * freq
    inside = omega[:, None] ** 2 + omega[None, :] ** 2 <= aperture_rad**2
    iy, ix = np.nonzero(inside)
    wx, wy = omega[ix] + tilt_rad[0], omega[iy] + tilt_rad[1]
    phase = chi(wx, wy, aberrations, lam)
    phase_per_defocus_m = (np.pi / lam) * (wx**2 + wy**2)
    mixture = np.zeros((fine_size, fine_size), dtype=np.float64)
    for offset, weight in zip(spread.defocus_offsets_m, spread.weights, strict=True):
        wave = np.zeros((fine_size, fine_size), dtype=np.complex128)
        wave[iy, ix] = np.exp(-1j * (phase + float(offset) * phase_per_defocus_m))
        intensity = np.abs(np.fft.ifft2(wave)) ** 2
        intensity /= intensity.sum()
        mixture += float(weight) * np.fft.fftshift(intensity)
    if source_fwhm_m:
        sigma = source_fwhm_m / math.sqrt(8 * math.log(2))
        source_transfer = np.exp(
            -2 * np.pi**2 * sigma**2 * (freq[:, None] ** 2 + freq[None, :] ** 2)
        )
        mixture = np.clip(np.fft.ifft2(np.fft.fft2(mixture) * source_transfer).real, 0, None)
    integrated = mixture.reshape(size, factor, size, factor).sum((1, 3))
    integrated /= integrated.sum()
    integrated.setflags(write=False)
    return integrated


def convolve_valid(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve a specimen halo and keep only pixels with complete support.

    No synthetic periodic boundary is introduced into the returned view.
    The caller renders the actual surrounding specimen as a halo.
    """
    if image.ndim != 2 or kernel.ndim != 2 or any(n % 2 == 0 for n in kernel.shape):
        raise ValueError("a 2D image and an odd 2D kernel are required")
    if any(a < b for a, b in zip(image.shape, kernel.shape, strict=True)):
        raise ValueError("specimen canvas is smaller than the probe kernel")
    py, px = kernel.shape[0] // 2, kernel.shape[1] // 2
    transfer = np.zeros(image.shape)
    transfer[: kernel.shape[0], : kernel.shape[1]] = kernel
    transfer = np.roll(transfer, (-py, -px), axis=(0, 1))
    blurred = np.fft.irfft2(np.fft.rfft2(image) * np.fft.rfft2(transfer), s=image.shape)
    return np.clip(blurred[py : image.shape[0] - py, px : image.shape[1] - px], 0, None)


__all__ = ["convolve_valid", "physical_probe_kernel"]
