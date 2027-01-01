"""The twin's raster pipeline: state in, the noise-free canvas and its counts out.

Everything here is a pure function of the arguments it is given, a
``RasterState`` value plus scan settings. That lets a test render a canvas
without building a whole microscope, and keeps ``twin.py`` about the instrument
rather than about interpolation.

The pipeline, in the order it runs (DESIGN §3.14): the geometric offsets are
computed first because they decide the pad (:func:`drift_geometry`); the
padded canvas is rendered (:func:`render_canvas`); the caller converts it per
detector and blurs it there, because the source blur acts on what a detector
integrated and the convolution is circular; each row is then read back at its
own residual offset and cropped (:func:`read_raster`); and the Poisson draw
and the detector response close it (:func:`counts_from`).

The analytic detector transfers (``carrier_detector_signal`` and the three
measured constants behind it) deliberately live in ``twin.py``: they are the
detector's response, not the raster, and the acquisition that owns them is
there. So does the detector-name refusal: deciding whether this column can
produce a signal means reading the configured roster and the physics behind
it, which is the instrument's question, not the raster's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..config import CameraGeometry, TwinBackendConfig
from ..instrument.types import BeamShift, ScanSettings, StagePosition
from ..physics import Aberrations, chi, probe_psf, wavelength_m
from ..physics.gold_film import GoldFilm
from ..physics.physical_probe import convolve_valid, physical_probe_kernel
from . import twin_levels, twin_noise

if TYPE_CHECKING:
    from .twin_samples import AtomicSample, SampleModel
    from .wave_renderer import WaveRenderer

#: The wave path counts real electrons instead: probe current / e * dwell.
ELECTRON_CHARGE_C = 1.602176634e-19
BLANKED_MEAN_COUNTS = 1.0
#: Tilt projection safety clamp: keeps cos() well away from zero so the
#: 1/cos foreshortening and mass-thickness factors stay bounded.
TILT_ABS_MAX_RAD = 1.2

# Aberrated-probe imaging model (twin world constants, not site config).
# HT and aperture are chosen so the pure-defocus blur reproduces the twin's
# historical gaussian scale: sigma ~= alpha/2 * |C1| = 15e-3 * |C1| — large
# enough that defocus dominates the pixel blur floor at micron-scale defocus,
# so the autofocus sharpness metric keeps converging.
_HT_V = 200e3
_WAVELENGTH_M = wavelength_m(_HT_V)  # ~2.508 pm at 200 kV
_APERTURE_SEMI_ANGLE_RAD = 30e-3  # probe convergence semi-angle alpha
# PSF kernels are evaluated on their own small FFT grid at the image pixel
# size. Physical 2.5 pm electrons cannot be angle-resolved on nm pixels, so
# the kernel uses a *sampling* wavelength lambda_s = 2*PAD*px*alpha (unless
# the physical wavelength is already larger, i.e. near-atomic pixels): in the
# geometric regime the aberration blur is wavelength-independent, and the
# inflated aperture-diffraction core (Airy sigma ~= 0.44*PAD*px ~= px/2 at
# PAD = 1.15) *is* the old px/2 pixel-blur floor, folded into the aperture.
_PSF_BAND_PAD = 1.15
_PSF_KERNEL_MAX_PX = 129
_PSF_CACHE_MAX = 8
# Below this crater sigma in render pixels the crater is sub-pixel: no blur,
# the pixel is thinned by the crater's area fraction instead.
_CRATER_BLUR_MIN_SIGMA_PX = 0.5
# A crystal's columns are imaged by a probe computed on a grid its geometric
# disc fills at most this share of (``lattice_transfer``, DESIGN §3.36). Past
# it on the kernel's own grid, that grid folds the probe's wave onto itself.
# The kernel is 129 of the frame's pixels, so the share is per pixel size:
# a pure defocus crosses it at ~80 nm on a 512 px search frame of 37 nm, ~39
# nm on a 1024 px frame of the same field, ~10 nm on probetune fine's 10 nm
# field, where the reload's untuned probe crosses it in focus (fill 1.56).
_PROBE_FILL = 0.5
# The largest grid that probe is computed on. Past it the probe is over 1024
# px across (74 nm on a 3 Mx search frame), where SrTiO3's {100} fringes pass
# under 1e-4 of their in-focus share: only the columns' mean is kept.
_LATTICE_PROBE_MAX_PX = 2048


@dataclass(frozen=True, eq=False)
class RasterState:
    """Everything the render pipeline reads off a twin, and nothing it does not.

    Built fresh per acquisition by ``TwinMicroscope._raster_state``. The two
    dose lists and the PSF cache are held by REFERENCE, not copied: the
    pipeline appends nothing to the lists but does populate the cache, and a
    copy would silently rebuild every transfer on every frame.

    ``eq=False`` for the same reason. A frozen dataclass with the default
    ``eq=True`` synthesises a ``__hash__`` over every field, and two of those
    fields are lists and one is a dict, so hashing a state — putting one in a
    set, or keying a cache by it — would raise ``TypeError`` at the one
    moment nobody is watching. Identity comparison is the honest answer for a
    value that is a window onto live mutable state anyway.
    """

    config: TwinBackendConfig
    sample: SampleModel | AtomicSample
    wave: WaveRenderer | None
    fov_m: float
    stage: StagePosition
    beam_shift: BeamShift
    camera_length_m: float
    aberrations: Aberrations
    beam_tilt_rad: tuple[float, float]
    dose_points: list[tuple[float, float, float]]
    dose_rects: list[tuple[float, float, float, float, float]]
    psf_cache: dict[tuple, np.ndarray]


def gaussian_blur(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """Sum-preserving circular gaussian blur, via the FFT the PSF path uses.

    One implementation, in ``twin_noise``: the crater's blur and the source
    blur are the same convolution, and keeping two copies is how the
    short-side clamp got fixed in one of them only.
    """
    return twin_noise.source_blur(image, sigma_px * twin_noise.FWHM_PER_SIGMA)


def drift_geometry(
    offsets_px: np.ndarray | None,
    *,
    distortion: tuple[tuple[float, float], tuple[float, float]] | None = None,
    size_px: int | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, int]]:
    """Split a scan's row offsets into what the origin absorbs and what the pad covers.

    A session's drift accumulates without bound — an hour of a quiet
    room's 0.02 nm/s is 2300 pixels at an atomic field — and padding a
    canvas by *that* would grow the render quadratically with the hour,
    and miss the PSF cache once per frame. Only the row-to-row excursion
    needs a pad: the frame's constant part (row 0's offset) folds into the
    render origin, where it costs nothing and is rendered exactly instead
    of interpolated. The pad is per axis, because drift shears along its
    own direction and scan noise never touches y at all.

    Returns ``(base_px, residual_px, (pad_y, pad_x))``. ``residual_px`` is
    ``None`` when every row sits at the same offset — a rigid
    displacement is the origin's business alone — and ``base_px`` is
    ``None`` too when nothing moved, which is exactly the un-drifted
    render (with all offsets zero the resample is skipped).

    ``distortion`` and ``size_px`` add the pad the scan's own affine map needs.
    The bound is the corner of the FULL raster — ``(|m00 - 1| + |m01|) * size / 2``
    per axis, since the map is taken about the frame's centre — so it is
    valid for a region scan anywhere in the frame and does not have to know
    where the region is. At 512 px and a 1 % anisotropy with a 0.5 % skew that
    is 5 px in x and 3 in y.
    """
    base = residual = None
    pad_y = pad_x = 0
    if offsets_px is not None and offsets_px.any():
        base = offsets_px[0]
        excursion = offsets_px - base
        if excursion.any():
            residual = excursion
            # One pixel over the excursion, so the bilinear read's second
            # sample is inside the canvas for either sign of the offset.
            pad_y = int(np.ceil(float(np.abs(excursion[:, 1]).max()))) + 1
            pad_x = int(np.ceil(float(np.abs(excursion[:, 0]).max()))) + 1
    if distortion is not None and size_px:
        (m00, m01), (m10, m11) = distortion
        half = float(size_px) / 2.0
        pad_x += int(np.ceil((abs(m00 - 1.0) + abs(m01)) * half)) + 1
        pad_y += int(np.ceil((abs(m10) + abs(m11 - 1.0)) * half)) + 1
    return base, residual, (pad_y, pad_x)


def tilt_cosines(stage: StagePosition) -> tuple[float, float]:
    """``(cos alpha, cos beta)`` at the clamp, the one place either is taken.

    Alpha tilt (about x) foreshortens the y-projection and beta tilt the
    x-projection, so every sampling coordinate this twin hands a renderer
    — a raster's, a 4D scan's, a single probe's, a TEM camera's — is
    foreshortened by these about the stage position
    (:func:`specimen_coordinates`). One implementation, because a probe that
    foreshortened differently from the raster around it would land
    somewhere the same field never sampled.
    """
    return (
        float(np.cos(np.clip(float(stage.alpha), -TILT_ABS_MAX_RAD, TILT_ABS_MAX_RAD))),
        float(np.cos(np.clip(float(stage.beta), -TILT_ABS_MAX_RAD, TILT_ABS_MAX_RAD))),
    )


def foreshorten(stage: StagePosition) -> np.ndarray:
    """The ``(x, y)`` divisor of a displacement on the tilted specimen.

    For a displacement only, such as the drift a probe walks during an
    exposure. A position goes through :func:`specimen_coordinates`, which
    foreshortens about the tilt axis rather than about the stage's origin.
    """
    cos_a, cos_b = tilt_cosines(stage)
    return np.array([cos_b, cos_a])


def specimen_coordinates(
    xs: np.ndarray, ys: np.ndarray, stage: StagePosition
) -> tuple[np.ndarray, np.ndarray]:
    """World metres to the tilted specimen's own coordinates, the ones a renderer samples.

    The goniometer turns the specimen about a tilt axis through the optical
    axis, so the specimen point on the axis — the stage position — stays where
    it is, and only the distance from it foreshortens: ``stage + (world -
    stage) / cos``. Dividing the whole world coordinate instead would scale
    about the stage's origin, and move a field 8 um out by about 0.1 um between
    the 0 and 10 degree frames of a tilt series. Beam shift is part of the
    distance: a probe shifted off the axis lands foreshortened.

    Written as ``world + (world - stage) * (1 / cos - 1)`` so that an untilted
    axis returns its world coordinate bit for bit.
    """
    cos_a, cos_b = tilt_cosines(stage)
    x0, y0 = float(stage.x or 0.0), float(stage.y or 0.0)
    return xs + (xs - x0) * (1.0 / cos_b - 1.0), ys + (ys - y0) * (1.0 / cos_a - 1.0)


def removal(
    config: TwinBackendConfig,
    dose_points: list[tuple[float, float, float]],
    dose_rects: list[tuple[float, float, float, float, float]],
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Fraction of the sample removed at each pixel, from the dose ledger.

    The model (config ``sputter_dwell_s`` = tau, ``crater_radius_m`` =
    sigma): a park of T seconds deposits a gaussian dose of total T over a
    crater of area A_c = 2 pi sigma², and the material at a dose density
    rho (s/m²) is thinned by 1 - exp(-rho A_c / tau) — so the crater
    centre of a T-second park reaches 1 - exp(-T / tau) at *every* render
    resolution. Fine pixels (sigma >= 0.5 px) see the crater's shape
    through a gaussian blur; coarser pixels see the crater's area
    fraction of their own thinning, so a 0.5 nm hole is a faint dot at
    8 nm pixels and invisible at 80 — the honest answer at survey
    magnification. Scan dose (rects) is a uniform density and needs no
    crater geometry.
    """
    rows, cols = ys.shape[0], xs.shape[0]
    px_x = float(xs[1] - xs[0]) if cols > 1 else 1.0
    px_y = float(ys[1] - ys[0]) if rows > 1 else 1.0
    area_px = abs(px_x * px_y)
    sigma_m = config.crater_radius_m
    tau = config.sputter_dwell_s
    crater_area = 2.0 * np.pi * sigma_m**2

    removal = np.zeros((rows, cols), dtype=np.float64)
    if dose_points:
        pts = np.asarray(dose_points, dtype=np.float64)
        c = np.round((pts[:, 0] - xs[0]) / px_x).astype(int)
        r = np.round((pts[:, 1] - ys[0]) / px_y).astype(int)
        inside = (c >= 0) & (c < cols) & (r >= 0) & (r < rows)
        if inside.any():
            seconds = np.zeros((rows, cols), dtype=np.float64)
            np.add.at(seconds, (r[inside], c[inside]), pts[inside, 2])
            sigma_px = sigma_m / np.sqrt(area_px)
            if sigma_px >= _CRATER_BLUR_MIN_SIGMA_PX:
                density = gaussian_blur(seconds, sigma_px) / area_px
                removal = 1.0 - np.exp(-density * crater_area / tau)
            else:
                fraction = min(1.0, crater_area / area_px)
                removal = fraction * (1.0 - np.exp(-seconds / tau))
    if dose_rects:
        density = np.zeros((rows, cols), dtype=np.float64)
        for x0, y0, x1, y1, per_m2 in dose_rects:
            c0 = int(np.ceil((x0 - xs[0]) / px_x - 0.5))
            c1 = int(np.floor((x1 - xs[0]) / px_x - 0.5)) + 1
            r0 = int(np.ceil((y0 - ys[0]) / px_y - 0.5))
            r1 = int(np.floor((y1 - ys[0]) / px_y - 0.5)) + 1
            c0, c1 = max(c0, 0), min(c1, cols)
            r0, r1 = max(r0, 0), min(r1, rows)
            if c0 < c1 and r0 < r1:
                density[r0:r1, c0:c1] += per_m2
        scan_removal = 1.0 - np.exp(-density * crater_area / tau)
        removal = 1.0 - (1.0 - removal) * (1.0 - scan_removal)
    return np.clip(removal, 0.0, 1.0)


def psf_transfer(
    cache: dict[tuple, np.ndarray],
    aberrations: Aberrations,
    tilt_rad: tuple[float, float],
    px: float,
    shape: tuple[int, int],
    optics: tuple[float, float] = (_WAVELENGTH_M, _APERTURE_SEMI_ANGLE_RAD),
) -> np.ndarray:
    """The probe's transfer on a frame's grid. ``optics`` is the wavelength and the aperture's
    semi-angle: the legacy constants unless the twin is told otherwise (:func:`probe_optics`)."""
    aperture = optics[1]
    kernel_px = min(_PSF_KERNEL_MAX_PX, min(shape))
    key = _optics_key(aberrations, tilt_rad, px, shape, optics)
    transfer = cache.get(key)
    if transfer is not None:
        return transfer
    sampling_wavelength = _sampling_wavelength(px, optics)
    kernel = probe_psf(
        aberrations,
        wavelength_m=sampling_wavelength,
        aperture_rad=aperture,
        pixel_size_m=px,
        size_px=kernel_px,
        tilt_rad=tilt_rad,
    )
    # Embed the centered kernel wrap-aligned at the origin of the full
    # image grid, then keep only its frequency response.
    padded = np.zeros(shape, dtype=np.float64)
    padded[:kernel_px, :kernel_px] = kernel
    padded = np.roll(padded, (-(kernel_px // 2), -(kernel_px // 2)), axis=(0, 1))
    transfer = np.fft.rfft2(padded)
    _keep(cache, key, transfer)
    return transfer


def _optics_key(
    aberrations: Aberrations,
    tilt_rad: tuple[float, float],
    px: float,
    shape: tuple[int, int],
    optics: tuple[float, float],
) -> tuple:
    """The rounded optical state a transfer is cached by."""
    wavelength, aperture = optics
    return (
        round(aberrations.c1_m, 13),
        round(aberrations.a1_m.real, 13),
        round(aberrations.a1_m.imag, 13),
        round(aberrations.b2_m.real, 13),
        round(aberrations.b2_m.imag, 13),
        round(aberrations.a2_m.real, 13),
        round(aberrations.a2_m.imag, 13),
        round(tilt_rad[0], 9),
        round(tilt_rad[1], 9),
        round(px, 15),
        shape,
        round(aberrations.c3_m, 13),
        round(aberrations.c5_m, 13),
        *(round(part, 13) for term in aberrations.high_orders for part in (term.real, term.imag)),
        round(wavelength, 16),
        round(aperture, 9),
    )


def _sampling_wavelength(px: float, optics: tuple[float, float]) -> float:
    """The wavelength a kernel is computed at: the physical one, or the one that fits the
    aperture into the frame's band (see the constant block)."""
    wavelength, aperture = optics
    return max(wavelength, 2.0 * _PSF_BAND_PAD * px * aperture)


def _keep(cache: dict[tuple, np.ndarray], key: tuple, transfer: np.ndarray) -> None:
    if len(cache) >= _PSF_CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = transfer


def probe_fill(
    aberrations: Aberrations,
    tilt_rad: tuple[float, float],
    px: float,
    size_px: int,
    optics: tuple[float, float] = (_WAVELENGTH_M, _APERTURE_SEMI_ANGLE_RAD),
) -> float:
    """How much of a ``size_px`` grid the probe's geometric disc spans, as a share of its width.

    On that grid the aperture is sampled every ``1 / (size_px * px)``, and a phase step ``s``
    between neighbouring samples is a ray landing ``s / 2 pi`` of the grid's width from the
    axis. So the largest step over pi is the share the disc spans. Over one, the grid's
    periodic wave lays the probe onto itself, and its intensity has fringes the probe has not.
    """
    aperture = optics[1]
    sampling = _sampling_wavelength(px, optics)
    freq = np.fft.fftfreq(size_px, d=px)
    wx = sampling * freq[None, :]
    wy = sampling * freq[:, None]
    inside = (wx**2 + wy**2) <= aperture**2
    phase = chi(wx + float(tilt_rad[0]), wy + float(tilt_rad[1]), aberrations, sampling)
    step = 0.0
    for axis in (0, 1):
        both = inside & np.roll(inside, -1, axis=axis)
        if both.any():
            jump = np.abs(np.roll(phase, -1, axis=axis) - phase)[both]
            step = max(step, float(jump.max()))
    return step / math.pi


def _fast_size(n: int) -> int:
    """The smallest ``2^a 3^b 5^c`` at least ``n``: a size the FFT takes quickly."""
    best = 1 << max(n - 1, 0).bit_length()
    five = 1
    while five < best:
        three = five
        while three < best:
            two = three
            while two < n:
                two *= 2
            best = min(best, two)
            three *= 3
        five *= 5
    return best


def _fold(kernel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """A centred kernel laid wrap-aligned on a grid of ``shape``, what overhangs it added back
    in: its intensity on the frame's period, which is how the frame's circular convolution
    takes it. A kernel no larger than the grid is only placed, as :func:`psf_transfer` does."""
    n = kernel.shape[0]
    rows, cols = shape
    offsets = np.arange(n) - n // 2
    by_row = np.zeros((rows, kernel.shape[1]))
    np.add.at(by_row, offsets % rows, kernel)
    out = np.zeros((rows, cols))
    np.add.at(out.T, offsets % cols, by_row.T)
    return out


def lattice_transfer(
    cache: dict[tuple, np.ndarray],
    aberrations: Aberrations,
    tilt_rad: tuple[float, float],
    px: float,
    shape: tuple[int, int],
    optics: tuple[float, float] = (_WAVELENGTH_M, _APERTURE_SEMI_ANGLE_RAD),
) -> np.ndarray | None:
    """The probe's transfer for a crystal's columns, or ``None`` where :func:`psf_transfer`'s
    kernel holds the probe and so is its transfer already (DESIGN §3.36).

    The kernel is computed on ``min(129, side)`` of the frame's pixels. A probe far from focus
    is wider than that, and the kernel's grid lays its wave onto itself: what the fold passes at
    a lattice's frequencies is the fold's, not the probe's. On a 3 Mx search frame, 870 nm out
    of focus, it passed 1.2e-2 at SrTiO3's {110} where the probe passes 8.7e-5 (in focus both
    pass 0.65): a lattice where the column shows none. Here the probe is computed on a grid
    its geometric disc fills at most half of, and its intensity is folded onto the frame, as the
    frame's circular convolution takes it, so each of the frame's frequencies passes what the
    probe passes. Past ``_LATTICE_PROBE_MAX_PX`` only the mean passes.
    """
    rows, cols = int(shape[0]), int(shape[1])
    kernel_px = min(_PSF_KERNEL_MAX_PX, rows, cols)
    fill = probe_fill(aberrations, tilt_rad, px, kernel_px, optics)
    if fill <= _PROBE_FILL:
        return None
    size = _fast_size(math.ceil(kernel_px * fill / _PROBE_FILL))
    key = ("lattice", size, *_optics_key(aberrations, tilt_rad, px, (rows, cols), optics))
    transfer = cache.get(key)
    if transfer is not None:
        return transfer
    if size > _LATTICE_PROBE_MAX_PX:
        transfer = np.zeros((rows, cols // 2 + 1), dtype=np.complex128)
        transfer[0, 0] = 1.0
    else:
        kernel = probe_psf(
            aberrations,
            wavelength_m=_sampling_wavelength(px, optics),
            aperture_rad=optics[1],
            pixel_size_m=px,
            size_px=size,
            tilt_rad=tilt_rad,
        )
        transfer = np.fft.rfft2(_fold(kernel, (rows, cols)))
    _keep(cache, key, transfer)
    return transfer


def lattice_blur(
    cache: dict[tuple, np.ndarray],
    aberrations: Aberrations,
    tilt_rad: tuple[float, float],
    image: np.ndarray,
    lattice: np.ndarray,
    px: float,
    optics: tuple[float, float] = (_WAVELENGTH_M, _APERTURE_SEMI_ANGLE_RAD),
) -> np.ndarray:
    """:func:`psf_blur`, with ``lattice`` (the columns' part of ``image``) imaged through
    :func:`lattice_transfer` and the rest through the kernel. Where the kernel holds the probe
    this is :func:`psf_blur` exactly."""
    transfer = lattice_transfer(cache, aberrations, tilt_rad, px, image.shape, optics)
    if transfer is None:
        return psf_blur(cache, aberrations, tilt_rad, image, px, optics)
    kernel = psf_transfer(cache, aberrations, tilt_rad, px, image.shape, optics)
    spectrum = np.fft.rfft2(image - lattice) * kernel + np.fft.rfft2(lattice) * transfer
    return np.clip(np.fft.irfft2(spectrum, s=image.shape), 0.0, None)


def psf_blur(
    cache: dict[tuple, np.ndarray],
    aberrations: Aberrations,
    tilt_rad: tuple[float, float],
    image: np.ndarray,
    px: float,
    optics: tuple[float, float] = (_WAVELENGTH_M, _APERTURE_SEMI_ANGLE_RAD),
) -> np.ndarray:
    """Circular FFT convolution with the aberrated probe PSF.

    The kernel (min(129, the canvas's short side) px at the current pixel
    size) is rendered by ``physics.probe_psf`` at the sampling wavelength
    (see the constant block: the px/2 pixel-blur floor is folded into the
    aperture diffraction) and cached as its padded frequency-domain
    transfer, keyed by the rounded optical state. Circular boundary
    handling matches the twin's historical frequency-domain gaussian
    exactly.

    The canvas is square unless a drifted raster padded its two axes by
    different amounts, so the transfer is keyed and built on the full
    shape rather than on one side of it.
    """
    transfer = psf_transfer(
        cache, aberrations, tilt_rad, px, (int(image.shape[0]), int(image.shape[1])), optics
    )
    blurred = np.fft.irfft2(np.fft.rfft2(image) * transfer, s=image.shape)
    return np.clip(blurred, 0.0, None)


def probe_optics(config: TwinBackendConfig) -> tuple[float, float]:
    """The analytic probe's wavelength and semi-angle. The legacy constants (200 kV, 30 mrad)
    whatever the config says, which the golden frames are pinned to; with
    ``projected_probe: analytic`` the config's own ``ht_v`` and ``aperture_rad``."""
    if config.projected_probe == "analytic":
        return (wavelength_m(config.ht_v), float(config.aperture_rad))
    return (_WAVELENGTH_M, _APERTURE_SEMI_ANGLE_RAD)


def uses_physical_probe(state: RasterState) -> bool:
    """Auto selects the physical probe for the connected film only."""
    return state.wave is None and (
        state.config.projected_probe == "physical"
        or (state.config.projected_probe == "auto" and isinstance(state.sample, GoldFilm))
    )


def _physical_kernel(state: RasterState, pixel_size_m: float) -> np.ndarray:
    config = state.config
    options = config.physical_probe
    illumination = config.illumination
    key = (
        "physical", state.aberrations, state.beam_tilt_rad, pixel_size_m,
        config.ht_v, config.aperture_rad, config.noise.source_fwhm_m,
        illumination.defocus_spread_m, illumination.points,
        options.tail_radii, options.sampling_factor, options.max_grid_px,
        options.support_radius_m,
    )
    hit = state.psf_cache.get(key)
    if hit is None:
        hit = physical_probe_kernel(
            state.aberrations, ht_v=config.ht_v, aperture_rad=config.aperture_rad,
            pixel_size_m=pixel_size_m, tilt_rad=state.beam_tilt_rad,
            source_fwhm_m=config.noise.source_fwhm_m,
            defocus_sigma_m=illumination.defocus_spread_m,
            defocus_points=illumination.points,
            tail_radii=options.tail_radii, sampling_factor=options.sampling_factor,
            max_grid_px=options.max_grid_px,
            support_radius_m=options.support_radius_m,
        )
        if len(state.psf_cache) >= _PSF_CACHE_MAX:
            state.psf_cache.pop(next(iter(state.psf_cache)))
        state.psf_cache[key] = hit
    return hit


def preflight_physical(state: RasterState, settings: ScanSettings) -> None:
    """Cheap on repeat: check the fine-probe and un-drifted canvas memory bounds."""
    if not uses_physical_probe(state):
        return
    factor = state.config.physical_probe.specimen_supersampling
    kernel = _physical_kernel(state, state.fov_m / settings.size_px / factor)
    _check_canvas(state, (settings.size_px * factor + kernel.shape[0] - 1,) * 2)
    if isinstance(state.sample, GoldFilm) and state.sample.morphology != "procedural":
        fine_px = state.fov_m / settings.size_px / factor
        half = (settings.size_px * factor / 2 + kernel.shape[0] // 2 - 0.5) * fine_px
        state.sample.coverage(
            *specimen_coordinates(
                state.stage.x + state.beam_shift.x + np.array([-half, half]),
                state.stage.y + state.beam_shift.y + np.array([-half, half]),
                state.stage,
            )
        )


def _check_canvas(state: RasterState, shape: tuple[int, int]) -> None:
    maximum = state.config.physical_probe.max_canvas_pixels
    if shape[0] * shape[1] > maximum:
        raise ValueError(
            f"physical specimen canvas {shape} exceeds max_canvas_pixels={maximum}; "
            "reduce the scan size/excursion or explicitly raise the memory bound"
        )


def _physical_canvas(
    state: RasterState, settings: ScanSettings, base_px: np.ndarray | None,
    pads: tuple[int, int],
) -> np.ndarray:
    factor = state.config.physical_probe.specimen_supersampling
    px = state.fov_m / settings.size_px
    fine_px = px / factor
    kernel = _physical_kernel(state, fine_px)
    halo = kernel.shape[0] // 2
    rows, cols = settings.size_px + 2 * pads[0], settings.size_px + 2 * pads[1]
    shape = (rows * factor + 2 * halo, cols * factor + 2 * halo)
    _check_canvas(state, shape)
    base_x, base_y = (0.0, 0.0) if base_px is None else base_px
    cos_a, cos_b = tilt_cosines(state.stage)
    xs, ys = specimen_coordinates(
        state.stage.x + state.beam_shift.x - state.fov_m / 2
        - (pads[1] + base_x) * px
        + (np.arange(shape[1]) + 0.5 - halo) * fine_px,
        state.stage.y + state.beam_shift.y - state.fov_m / 2
        - (pads[0] + base_y) * px
        + (np.arange(shape[0]) + 0.5 - halo) * fine_px,
        state.stage,
    )
    image = state.sample.render(xs, ys)
    if state.dose_points or state.dose_rects:
        image *= 1 - removal(state.config, state.dose_points, state.dose_rects, xs, ys)
    # A scanning signal is integral object(r) P(r - scan_position) dr:
    # correlation with probe intensity. The flip fixes the sign of odd
    # aberrations and tilt; a symmetric defocus kernel cannot test this.
    image = convolve_valid(image, kernel[::-1, ::-1]) / (cos_a * cos_b)
    return image.reshape(rows, factor, cols, factor).mean((1, 3))


def render_canvas(
    state: RasterState,
    settings: ScanSettings,
    detector: str | None = None,
    *,
    base_px: np.ndarray | None = None,
    pads: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Noise-free defocus-blurred view for the current state, float64.

    Row index follows +y, column index follows +x; pixel centers sampled.
    Alpha tilt (about x) foreshortens the y-projection, beta tilt (about y)
    the x-projection: the world is sampled at pixel/cos(tilt) about the
    stage position (:func:`specimen_coordinates`) and the whole image is
    brightened by the mass-thickness factor 1/(cos(a)*cos(b)).

    ``base_px`` and ``pads`` are the drifted raster, as ``drift_geometry``
    split it: the sampling origin slides by the
    frame's constant displacement and the coordinates grow by the pad on
    every side, so that ``read_raster`` can then read each row at its own
    residual offset. Both renderers take arbitrary coordinate arrays, and
    on the wave path this is a resampling question, so the cached
    supercell image is reused rather than rebuilt. The defaults are what
    a caller with no drift asks for, and they render exactly the
    un-drifted coordinates.
    """
    if uses_physical_probe(state):
        return _physical_canvas(state, settings, base_px, pads)
    size = settings.size_px
    fov = state.fov_m
    px = fov / size
    pad_y, pad_x = pads
    base_x = 0.0 if base_px is None else float(base_px[0])
    base_y = 0.0 if base_px is None else float(base_px[1])
    # Beam shift displaces the probe, and the scan rides on the probe: the
    # sampled field translates exactly as if the stage had moved with it.
    x0 = float(state.stage.x) + state.beam_shift.x
    y0 = float(state.stage.y) + state.beam_shift.y
    # Transform the sampling coordinates once, up front, so the particle
    # field and the background texture see the same tilt projection.
    cos_a, cos_b = tilt_cosines(state.stage)
    columns = np.arange(-pad_x, size + pad_x) + 0.5 - base_x
    lines = np.arange(-pad_y, size + pad_y) + 0.5 - base_y
    xs, ys = specimen_coordinates(
        x0 - fov / 2.0 + columns * px, y0 - fov / 2.0 + lines * px, state.stage
    )

    name = detector or "HAADF"
    # Whether this column can produce a signal called ``name`` at all is the
    # caller's question, asked before this function is entered: the analytic
    # renderer draws a single field and would otherwise answer a segment name
    # with it, byte-identical to the whole detector's and silently wrong, but
    # telling a bad segment from a typo means reading the configured roster
    # and the twin's physics. ``TwinMicroscope._render_canvas`` asks it.
    if state.wave is not None:
        # The kernel images the crystal under the column's probe; damage
        # is in its atoms (``TwinMicroscope._bring_damage_up``, DESIGN §3.38)
        # rather than a thinning of the image, tilt keeps the projection
        # approximation above. No PSF convolution either: the aberrated
        # probe is already inside the kernel's coefficients.
        image = state.wave.render(
            xs,
            ys,
            aberrations=state.aberrations,
            tilt_rad=state.beam_tilt_rad,
            detector=name,
            camera_length_m=state.camera_length_m,
        )
        image /= cos_a * cos_b
    else:
        # The sample renders (particles + background) before the blur, so
        # it defocuses realistically; then mass-thickness brightening for
        # the projected (tilted) sample.
        fraction_of = getattr(state.sample, "detector_fraction", None)
        optics = probe_optics(state.config)
        lattice = None
        if fraction_of is not None:
            # A scene world (DESIGN §3.38): this detector's share of the beam, as on the wave path.
            image = fraction_of(xs, ys, name, state.config.detectors, state.camera_length_m)
        else:
            # A crystal's columns, where the kernel cannot hold the probe, are imaged by the
            # probe itself (``lattice_transfer``, DESIGN §3.36): a sample that draws a lattice
            # says which part of its field it is (``render_lattice``: the lamellae's columns,
            # MoS2's, the gold particles' fringes). Elsewhere the field is what it always was.
            layered = getattr(state.sample, "render_lattice", None)
            kernel_px = min(_PSF_KERNEL_MAX_PX, len(xs), len(ys))
            if layered is not None and probe_fill(
                state.aberrations, state.beam_tilt_rad, px, kernel_px, optics
            ) > _PROBE_FILL:
                image, lattice = layered(xs, ys)
            else:
                image = state.sample.render(xs, ys)
        if state.dose_points or state.dose_rects:
            # Sputtering thins the sample where the beam rested: less mass
            # under the probe, so less signal — before the tilt brightening
            # and the blur, like any other property of the sample.
            kept = 1.0 - removal(state.config, state.dose_points, state.dose_rects, xs, ys)
            image *= kept
            if lattice is not None:
                lattice = lattice * kept
        image /= cos_a * cos_b
        if lattice is None:
            image = psf_blur(
                state.psf_cache, state.aberrations, state.beam_tilt_rad, image, px, optics
            )
        else:
            image = lattice_blur(
                state.psf_cache, state.aberrations, state.beam_tilt_rad, image,
                lattice / (cos_a * cos_b), px, optics,
            )
    return image


def read_raster(
    canvas: np.ndarray,
    settings: ScanSettings,
    residual_px: np.ndarray | None,
    pads: tuple[int, int],
    *,
    distortion: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> np.ndarray:
    """The rectangle the beam swept, read off a padded canvas row by row.

    ``settings.region`` returns the sub-rectangle of that same raster:
    the full frame is rendered and then cropped, so a region scan is
    *exactly* the part of the frame the same scan without a region would
    have produced. Cropping the sampling coordinates instead would be
    cheaper but would not be the same picture — the probe PSF and the
    source blur are circular FFT convolutions whose kernels are sized
    from the array they act on, so a crop rendered (or blurred) on its
    own gets a different kernel and different wrap-around at its edges. A
    region must not change what the instrument sees, only how much of it
    is scanned.

    The crop keeps its own pad margin on both sides, so cropping first
    and resampling second is exactly resampling first and cropping
    second, one canvas cheaper.

    ``distortion`` is ``TwinNoiseConfig.scan_distortion``: the raster is read
    at ``centre + M @ (p - centre)`` in the FULL frame's coordinates, so a
    region scan is still the part of the distorted frame the same scan without
    a region would have produced.
    """
    pad_y, pad_x = pads
    row0 = col0 = 0
    if settings.region is not None:
        rows, cols = settings.region.pixel_slice(settings.size_px)
        row0, col0 = rows.start, cols.start
        # Padded index = unpadded index + pad. With pad = 0 — no drift —
        # this is exactly canvas[rows, cols].
        canvas = canvas[rows.start : rows.stop + 2 * pad_y, cols.start : cols.stop + 2 * pad_x]
    if residual_px is None and distortion is None:
        return canvas
    warp = None
    if distortion is not None:
        (m00, m01), (m10, m11) = distortion
        centre = float(settings.size_px) / 2.0
        # local = M @ (absolute - centre) + centre - origin, absolute = local + origin
        warp = (
            ((m00, m01), (m10, m11)),
            (
                m00 * (col0 - centre) + m01 * (row0 - centre) + centre - col0,
                m10 * (col0 - centre) + m11 * (row0 - centre) + centre - row0,
            ),
        )
    offsets = residual_px
    if offsets is None:
        offsets = np.zeros((int(canvas.shape[0]) - 2 * pad_y, 2), dtype=np.float64)
    return twin_noise.resample_rows(canvas, offsets, pads, warp=warp)


def counts_from(
    config: TwinBackendConfig,
    rng: np.random.Generator,
    expected: np.ndarray,
    detector: str | None = None,
    scale: float = 1.0,
    levels: twin_levels.Levels | None = None,
) -> np.ndarray:
    """Poisson, the detector response, and the clip into the frame's dtype.

    ``scale`` turns the electrons drawn into an analogue detector's counts
    (``haadf_full_scale_counts``); at 1.0 it is not applied, and counts are electrons.

    ``levels`` is the detector-levels model's word for this channel (DESIGN §3.14.1;
    ``None`` with the model off): on a world that counts in the column's units the analogue
    chain replaces the Poisson draw and ``scale``, and is the detector's whole response, so the
    noise block's shared response and the channel's ``segment_dark_counts`` are not drawn on
    top of it (they would count its dark level and read noise twice); on one that counts
    electrons the gain multiplies the draw and a change of offset shifts it.

    The tail of the noise stage, shared by every acquisition this twin
    makes. Saturation lives here rather than in ``twin_noise`` because the
    range belongs to the frame's dtype, not to the detector model. The
    source blur is deliberately NOT here: it is an image effect, so it
    applies to a scanned frame and not to a diffraction pattern.

    ``detector`` names the channel so its own dark level
    (``TwinNoiseConfig.segment_dark_counts``) lands after the shared response;
    a channel without one draws nothing extra, so the default path is
    bit-for-bit what it was.
    """
    noise = config.noise
    if levels is not None and levels.analogue:
        counts = twin_levels.analogue_counts(expected, levels, rng)
        return np.clip(counts, 0, np.iinfo(np.uint16).max).astype(np.uint16)
    counts = rng.poisson(expected)
    if scale != 1.0:
        counts = np.rint(counts * scale)
    if levels is not None and levels.gain_factor != 1.0:
        counts = np.rint(counts * levels.gain_factor)
    if levels is not None and levels.shift_counts != 0.0:
        counts = np.rint(counts + levels.shift_counts)
    if noise.changes_counts:
        counts = np.rint(
            twin_noise.detector_response(
                counts,
                gain=noise.detector_gain,
                offset_counts=noise.detector_offset_counts,
                readout_sigma=noise.readout_noise_counts,
                rng=rng,
            )
        )
    dark = noise.segment_dark_counts.get(detector, 0.0) if detector is not None else 0.0
    if dark != 0.0:
        counts = np.rint(counts + float(dark))
    return np.clip(counts, 0, np.iinfo(np.uint16).max).astype(np.uint16)


def readout_floor_counts(config: TwinBackendConfig, detector: str) -> float:
    """The counts :func:`counts_from` adds to ``detector`` before any electron lands.

    The shared offset plus the channel's own dark level: what a blanked scan of
    it reads on average, and 0.0 on a twin without either. A segment frame
    carries it (``extra["segment"]["readout_floor_counts"]``) so a DPC
    reduction can tell a detector without a floor from a dark scan that missed
    one, which the pixels alone cannot (``analysis/dpc.py``).
    """
    noise = config.noise
    return float(noise.detector_offset_counts) + float(
        noise.segment_dark_counts.get(detector, 0.0)
    )


@dataclass(frozen=True)
class CameraResponse:
    """The gain, offset and readout a camera frame was put through, for its record."""

    gain_counts_per_e: float
    offset_counts: float
    readout_sigma_counts: float
    #: True until an on-site measurement confirms these three numbers.
    provisional: bool

    @property
    def changes_counts(self) -> bool:
        return (
            self.gain_counts_per_e != 1.0
            or self.offset_counts != 0.0
            or self.readout_sigma_counts != 0.0
        )

    def as_record(self) -> dict[str, float | bool]:
        """The frame's ``extra["camera_response"]``: plain values, a copy per call."""
        return {
            "gain_counts_per_e": self.gain_counts_per_e,
            "offset_counts": self.offset_counts,
            "readout_sigma_counts": self.readout_sigma_counts,
            "provisional": self.provisional,
        }


def camera_response(config: TwinBackendConfig, camera: CameraGeometry) -> CameraResponse:
    """The response a frame on ``camera`` gets: the camera's own, or the shared block's.

    A camera that has been measured carries its three numbers on its row
    (``CameraGeometry``); one that has not falls back to ``TwinNoiseConfig``'s
    shared gain / offset / readout, and says its response is provisional.
    """
    if camera.has_response:
        assert camera.gain_counts_per_e is not None  # has_response says so
        assert camera.offset_counts is not None and camera.readout_sigma_counts is not None
        return CameraResponse(
            gain_counts_per_e=float(camera.gain_counts_per_e),
            offset_counts=float(camera.offset_counts),
            readout_sigma_counts=float(camera.readout_sigma_counts),
            provisional=camera.response_provisional,
        )
    noise = config.noise
    return CameraResponse(
        gain_counts_per_e=float(noise.detector_gain),
        offset_counts=float(noise.detector_offset_counts),
        readout_sigma_counts=float(noise.readout_noise_counts),
        provisional=True,
    )


def camera_counts_from(
    config: TwinBackendConfig,
    rng: np.random.Generator,
    camera: CameraGeometry,
    expected: np.ndarray,
) -> np.ndarray:
    """Poisson and the camera's response, as float32 counts with no 16-bit well.

    The camera-plane counterpart of :func:`counts_from`. A camera frame is
    float32 in the camera's own counts (``CameraGeometry``): the EMPAD's
    10^6 : 1 range has no 65535 well, and at its 155 ADU per electron the
    clip ``counts_from`` applies to a STEM frame would saturate a
    bright-field pixel the real detector reads without trouble. The counts
    are not rounded either — a camera's calibrated output is not an integer,
    and the EMPAD writes floats. The response is :func:`camera_response`'s,
    applied only when it changes anything, so the seeded stream of a camera
    with the identity response is exactly what it was.
    """
    response = camera_response(config, camera)
    counts = rng.poisson(expected).astype(np.float64)
    if response.changes_counts:
        counts = twin_noise.detector_response(
            counts,
            gain=response.gain_counts_per_e,
            offset_counts=response.offset_counts,
            readout_sigma=response.readout_sigma_counts,
            rng=rng,
        )
    return np.clip(counts, 0.0, None).astype(np.float32)


__all__ = [
    "BLANKED_MEAN_COUNTS",
    "ELECTRON_CHARGE_C",
    "TILT_ABS_MAX_RAD",
    "CameraResponse",
    "RasterState",
    "camera_counts_from",
    "camera_response",
    "counts_from",
    "drift_geometry",
    "foreshorten",
    "gaussian_blur",
    "lattice_blur",
    "lattice_transfer",
    "probe_fill",
    "psf_blur",
    "psf_transfer",
    "read_raster",
    "readout_floor_counts",
    "removal",
    "render_canvas",
    "specimen_coordinates",
    "tilt_cosines",
]
