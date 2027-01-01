"""Single side band ptychography: a direct phase image from a focused-probe 4D scan.

The oldest and fastest ptychographic reconstruction (Rodenburg & Bates, Phil.
Trans. R. Soc. A 339, 521 (1992); Pennycook et al., Ultramicroscopy 151, 160
(2015)), and the one an operator can be shown seconds after a scan. Fourier
transforming the 4D set over the probe positions gives ``G(K_f, Q_p)``, and
for a weak phase object every spatial frequency ``Q_p`` of the specimen lives
where the bright-field disc overlaps ONE of its two shifted copies (the
"trotters"): with the aperture ``A(K) = a(K) exp(-i chi(K))``,

    G(K_f, Q_p) / N = i phi(Q_p) [A*(K_f) A(K_f - Q_p) - A(K_f) A*(K_f + Q_p)],

so on the trotter where ``|K_f - Q_p| < alpha`` and ``|K_f + Q_p| >= alpha``
the bracket is ``a^2 exp(+i chi(K_f) - i chi(K_f - Q_p))`` and the sum over it,
divided by the pixels summed and the mean bright-field intensity ``a^2``, is
``i N phi(Q_p)`` — the object's phase spectrum with the aberrations
divided out. Where both copies overlap the two terms cancel, and beyond
``2 alpha`` there is nothing: SSB has no super-resolution and needs no
iteration, and its transfer stops at twice the aperture. Everything here is
derived from that one line, and the sign and side conventions are pinned by
a test that reconstructs a twin MoS2 scan and finds its columns where the
crystal put them, positive.

The paper this was written beside (Yuan et al., Nature 647, 364 (2025)) keeps
SSB next to its iterative reconstructions for exactly this reason: at a few
electrons per pattern the iterative engines can diverge, and SSB cannot. Its
one artefact on a thick column — a dip at the centre of a heavy column where
the phase wraps past the weak-phase regime — is what
:meth:`SSBResult.phase_with_offset` (Hofer et al., Ultramicroscopy 258,
113922 (2024)) is for: a uniform phase offset between the zero frequency and
every other one.

Pure numpy; nothing here touches an instrument. Memory is bounded by the
bright-field pixels, not the camera: only ``K_f`` inside the disc can sit on a
trotter, so a 128-square camera at a 13 mrad probe on a 68 mrad readout keeps
about 475 of its 16384 pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..physics.aberrations import Aberrations, chi, wavelength_m
from ..physics.wave.units import wavelength_a

#: Bright-field pixels per chunk of the trotter sum: bounds the (P, Q) work
#: arrays at ~128 MB for a 128-square scan.
_CHUNK_PIXELS = 512


@dataclass(frozen=True)
class SSBResult:
    """The reconstructed object's Fourier spectrum and what went into it.

    ``object_fourier`` is on the scan's own FFT grid, ``(ny, nx)`` complex,
    with the zero frequency set to ``ny * nx`` — unit transmission — so that
    ``ifft2`` gives ``1 + i phi(r)`` for a weak phase object and
    :attr:`phase` is ``phi`` in radians, on the scan raster: pixel ``(iy, ix)``
    is the probe position ``(iy, ix)`` of the scan.
    """

    object_fourier: np.ndarray
    #: (dy, dx) of the image in ångström: the scan step.
    pixel_a: tuple[float, float]
    #: Bright-field pixels summed for each ``Q_p`` (0 where the trotter is empty).
    trotter_pixels: np.ndarray
    bright_field_pixels: int
    #: Mean counts per bright-field pixel per pattern — the ``a^2`` the sum is normalised by.
    mean_bright_field_counts: float
    #: The radius in scan-frequency pixels out to which any trotter exists (``2 alpha / lambda``).
    cutoff_inv_a: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.object_fourier.shape  # type: ignore[return-value]

    @property
    def complex_object(self) -> np.ndarray:
        return np.fft.ifft2(self.object_fourier)

    @property
    def phase(self) -> np.ndarray:
        """The object phase in radians, on the scan raster: the LINEAR estimate ``Im(O)``.

        SSB is a weak-phase method — its one line holds to first order in
        ``phi`` — so its natural output is the linear part of ``1 + i phi``,
        not ``angle(O)``. The two agree while ``phi`` is small; where the
        noise is not (one electron per pattern gives a phase noise near a
        radian per pixel) ``angle`` wraps at ``+/- pi`` and turns Gaussian
        noise into a clipped one. Electron-counted low-dose patterns then look
        worse than the same patterns raw, because a raw set's camera pedestal
        scales ``phi`` down and so keeps ``angle`` linear. ``Im`` has no such
        regime.
        """
        return np.imag(self.complex_object)

    def phase_with_offset(self, offset_rad: float) -> np.ndarray:
        """The phase offset method of contrast-reversal correction (Hofer et al. 2024).

        Every non-zero frequency is turned by ``offset_rad`` against the zero
        frequency before the (linear) phase is taken: ``Im(e^{i d} (O - 1))``,
        a rotation of the complex object's contrast. Yuan et al. use 0.8 rad
        on their 3.8 nm MAPbI3, chosen on noise-free simulations as the offset
        that removes the dip on the Pb-I columns while keeping contrast on the
        light ones. The SIGN is a convention: in this module's ``1 + i phi``
        the best offset on the twin's MAPbI3 is negative, so the paper's
        positive 0.8 is this module's negative one. Zero is
        :attr:`phase` exactly.
        """
        turned = self.object_fourier.copy()
        turned[1:, :] *= np.exp(1j * float(offset_rad))
        turned[0, 1:] *= np.exp(1j * float(offset_rad))
        return np.imag(np.fft.ifft2(turned))

    @property
    def wrapped_phase(self) -> np.ndarray:
        """``angle(O)``, the conventional output, for comparison with codes that take it."""
        return np.angle(self.complex_object)


def camera_angles(
    shape: tuple[int, int], angular_pixel_rad: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """(theta_y, theta_x) of a camera's pixel CENTRES, radians, rows = y.

    The camera's outer pixel edges sit at ``+/- max_angle`` (DESIGN §3.14), so
    the centres are ``(i - (n - 1) / 2) * pixel`` and an even camera has no
    pixel on the optic axis.
    """
    ny, nx = int(shape[0]), int(shape[1])
    dy, dx = float(angular_pixel_rad[0]), float(angular_pixel_rad[1])
    return (np.arange(ny) - (ny - 1) / 2.0) * dy, (np.arange(nx) - (nx - 1) / 2.0) * dx


def ssb_reconstruct(
    patterns: np.ndarray,
    *,
    scan_step_a: float | tuple[float, float],
    angular_pixel_rad: float | tuple[float, float],
    aperture_rad: float,
    ht_v: float,
    aberrations: Aberrations | None = None,
    bright_field_fraction: float = 1.0,
    camera_rotation_rad: float = 0.0,
) -> SSBResult:
    """Reconstruct one focused-probe 4D scan by single side band ptychography.

    ``patterns`` is ``(ny, nx, ky, kx)``: a camera frame per probe position of
    a raster scanned ``ny`` rows by ``nx`` columns, in counts (the gain cancels
    in the normalisation; the offset must already be off). ``scan_step_a`` is
    the raster's pitch in ångström, ``angular_pixel_rad`` the camera's
    ``(dy, dx)`` (a scalar for a square pixel), ``aperture_rad`` the probe's
    convergence semi-angle and ``ht_v`` the high tension. ``aberrations``
    divides ``chi`` out of the trotter phase — a defocused probe's SSB is
    otherwise blurred by exactly the defocus — and ``None`` is the aberration
    free probe. ``bright_field_fraction`` shrinks the disc the trotters are
    drawn on, for a camera whose disc edge is not sharp.

    The twin's own frames need no permutation: the camera's rows are ``k_y``
    and the scan's rows are ``y``, both increasing with the index, and the
    kernel's far field is the numpy forward transform of the exit wave, which
    is the convention the module docstring's line is written in. A real
    camera sits turned against the scan by some angle: ``camera_rotation_rad``
    turns every bright-field pixel's ``K_f`` by it before the trotters are
    drawn (``kx' = kx cos - ky sin``, ``ky' = kx sin + ky cos``), so a frame
    whose content is turned by ``-theta`` is read with ``+theta``, which is
    the angle :func:`autoacem.analysis.ptycho_calibration.fit_rotation`
    measures from the same patterns. A mirrored camera (the EMPAD's)
    is flipped top to bottom BEFORE this; no rotation undoes a mirror.
    """
    data = np.asarray(patterns)
    if data.ndim != 4:
        raise ValueError(f"patterns must be (ny, nx, ky, kx), got {data.shape}")
    ny, nx, ky, kx = data.shape
    if ny < 2 or nx < 2:
        raise ValueError(f"a scan needs at least 2 x 2 probe positions, got {ny} x {nx}")
    step = (scan_step_a, scan_step_a) if np.isscalar(scan_step_a) else tuple(scan_step_a)
    if len(step) != 2 or not all(float(s) > 0.0 for s in step):
        raise ValueError(f"scan_step_a must be a positive (dy, dx) or scalar, got {scan_step_a}")
    pixel = (
        (angular_pixel_rad, angular_pixel_rad)
        if np.isscalar(angular_pixel_rad)
        else tuple(angular_pixel_rad)
    )
    if len(pixel) != 2 or not all(float(p) > 0.0 for p in pixel):
        raise ValueError(f"angular_pixel_rad must be positive, got {angular_pixel_rad}")
    alpha = float(aperture_rad)
    if alpha <= 0.0:
        raise ValueError(f"aperture_rad must be positive, got {aperture_rad}")
    if not 0.0 < float(bright_field_fraction) <= 1.0:
        raise ValueError(f"bright_field_fraction is within (0, 1], got {bright_field_fraction}")
    lam_a = wavelength_a(ht_v)
    lam_m = wavelength_m(ht_v)

    theta_y, theta_x = camera_angles((ky, kx), (float(pixel[0]), float(pixel[1])))
    theta = np.hypot(theta_y[:, None], theta_x[None, :])
    disc = theta <= alpha * float(bright_field_fraction)
    if disc.sum() < 4:
        raise ValueError(
            f"the bright-field disc covers {int(disc.sum())} camera pixels at "
            f"{alpha * 1e3:.1f} mrad and {float(pixel[0]) * 1e3:.3f} mrad/px; SSB needs a "
            f"sampled disc"
        )
    # K_f of every bright-field pixel, 1/Å (theta / lambda), as (P, 2) in (x, y).
    iy, ix = np.nonzero(disc)
    kf = np.stack([theta_x[ix], theta_y[iy]], axis=-1) / lam_a
    if float(camera_rotation_rad) != 0.0:
        c, s = math.cos(float(camera_rotation_rad)), math.sin(float(camera_rotation_rad))
        kf = kf @ np.array([[c, s], [-s, c]])  # rows are (x, y): x' = xc - ys, y' = xs + yc
    alpha_k = alpha / lam_a

    # G(K_f, Q_p): the scan-frequency transform of every bright-field pixel.
    bright = np.ascontiguousarray(data[:, :, iy, ix], dtype=np.float32)  # (ny, nx, P)
    mean_counts = float(bright.mean())
    if not mean_counts > 0.0:
        raise ValueError("the bright-field disc holds no counts; nothing to reconstruct")
    g = np.fft.fft2(bright, axes=(0, 1)).astype(np.complex64)  # (ny, nx, P)
    g = g.reshape(ny * nx, -1).T  # (P, Q)

    # Q_p on the scan's FFT grid, 1/Å, as (Q, 2) in (x, y).
    qy = np.fft.fftfreq(ny, d=float(step[0]))
    qx = np.fft.fftfreq(nx, d=float(step[1]))
    q = np.stack(np.meshgrid(qx, qy, indexing="xy"), axis=-1).reshape(-1, 2)  # (Q, 2)

    correct = aberrations is not None and any(
        v != 0.0 for v in (aberrations.to_controls().values())
    )
    total = np.zeros(ny * nx, dtype=np.complex128)
    count = np.zeros(ny * nx, dtype=np.int64)
    for start in range(0, len(kf), _CHUNK_PIXELS):
        stop = min(len(kf), start + _CHUNK_PIXELS)
        k = kf[start:stop]  # (p, 2)
        minus = k[:, None, :] - q[None, :, :]  # K_f - Q_p, (p, Q, 2)
        plus = k[:, None, :] + q[None, :, :]
        trotter = (np.hypot(minus[..., 0], minus[..., 1]) < alpha_k) & (
            np.hypot(plus[..., 0], plus[..., 1]) >= alpha_k
        )
        block = g[start:stop]
        if correct:
            assert aberrations is not None
            phase_here = chi(k[:, 0] * lam_a, k[:, 1] * lam_a, aberrations, lam_m)  # (p,)
            phase_there = chi(minus[..., 0] * lam_a, minus[..., 1] * lam_a, aberrations, lam_m)
            block = block * np.exp(-1j * (phase_here[:, None] - phase_there)).astype(np.complex64)
        total += np.sum(np.where(trotter, block, 0.0), axis=0)
        count += trotter.sum(axis=0)
    spectrum = np.zeros(ny * nx, dtype=np.complex128)
    filled = count > 0
    spectrum[filled] = total[filled] / (count[filled] * mean_counts)
    spectrum = spectrum.reshape(ny, nx)
    spectrum[0, 0] = ny * nx  # unit transmission: ifft2 -> 1 + i phi
    return SSBResult(
        object_fourier=spectrum,
        pixel_a=(float(step[0]), float(step[1])),
        trotter_pixels=count.reshape(ny, nx),
        bright_field_pixels=int(disc.sum()),
        mean_bright_field_counts=mean_counts,
        cutoff_inv_a=2.0 * alpha_k,
    )


def count_electrons(
    patterns: np.ndarray, gain_counts_per_e: float, *, offset_counts: float = 0.0
) -> np.ndarray:
    """Camera counts to whole electrons: ``round((counts - offset) / gain)``, floored at zero.

    What an event-driven camera does in hardware and what the EMPAD's data can
    do in software while the occupancy is low: at 155 ADU per electron with a
    6.2 ADU readout sigma the single-electron peak is 25 sigma
    from zero, so rounding recovers the count and discards the readout noise —
    which at one or two electrons per pattern is not small against the shot
    noise of a trotter sum (475 bright-field pixels of 0.04 e rms each are
    0.9 e rms, beside 1.7 real electrons). Above a few electrons per PIXEL the
    rounding starts to bias the sum and counting should stop; a low-dose scan
    stays far below that (0.2 e per pixel at 1000 e/Å² on the twin).
    """
    gain = float(gain_counts_per_e)
    if gain <= 0.0:
        raise ValueError(f"gain_counts_per_e must be positive, got {gain_counts_per_e}")
    electrons = np.rint((np.asarray(patterns, dtype=np.float32) - float(offset_counts)) / gain)
    return np.maximum(electrons, 0.0, dtype=np.float32)


def stack_series(frames: list, scan_shape: tuple[int, int]) -> np.ndarray:
    """``(ny, nx, ky, kx)`` float32 from a series' frames in scan order."""
    ny, nx = int(scan_shape[0]), int(scan_shape[1])
    if len(frames) != ny * nx:
        raise ValueError(f"{len(frames)} frames do not fill a {ny} x {nx} scan")
    first = np.asarray(frames[0].data)
    out = np.empty((ny * nx, *first.shape), dtype=np.float32)
    for index, frame in enumerate(frames):
        out[index] = frame.data
    return out.reshape(ny, nx, *first.shape)


__all__ = ["SSBResult", "camera_angles", "count_electrons", "ssb_reconstruct", "stack_series"]
