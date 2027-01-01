"""The twin's noise sources, as pure functions of (expectation, rng, config, time).

Nothing here reaches for the twin's state: each function takes what it needs
and returns a new array, so every source can be tested against its own
arithmetic and the twin's ``acquire_stem_frames`` stays a readable sequence of
five named steps.

The order is fixed, and so is the draw order of the twin's seeded generator:
drift and scan noise (the geometry of the raster) before the source blur (an
image effect), before the Poisson draw, before the detector response. That is
the order they are COMPUTED in -- the geometric offsets decide the pad the
canvas is rendered on -- while the caller APPLIES the blur to the padded
canvas before reading the rows back at their offsets, because the convolution
is circular and a band cropped first would wrap its own edges into each other
(``TwinMicroscope.acquire_stem_frames``). A source at its default draws
nothing at all, so switching one on cannot silently reshuffle the noise of
the others.

Units are SI at the boundary — metres, seconds, metres per second — and the
caller converts to pixels, because only the caller knows the pixel size.
Arrays are ``(..., ny, nx)`` with rows = y, and every function takes an
``xp`` handle so a CuPy array module can be substituted.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..config import TwinNoiseConfig

#: A Gaussian's full width at half maximum, in units of its sigma.
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def row_offsets_m(
    config: TwinNoiseConfig,
    rows: int,
    row_time_s: float,
    t_start_s: float,
    *,
    last_stage_move: tuple[float, float, float] | None = None,
    rng: Any = None,
    trajectory_start_s: float = 0.0,
) -> np.ndarray:
    """Where the sample is when each row of a scan is swept, as (rows, 2) metres.

    ``trajectory_start_s`` is the twin time the relaxing drift began -- when
    the noise block was set -- and its term below is the distance the excess
    velocity has travelled since, ``v_r * tau * (1 - exp(-(t - t0) / tau))``.

    ``(dx, dy)`` is the SAMPLE's displacement in world (stage) axes at
    ``t_start_s + row * row_time_s`` — absolute twin time, not time since the
    frame began, because a session's drift accumulates and a field really
    does walk away from where it was parked. Three terms:

    * constant velocity, ``v * t``;
    * an exponential settle after the last stage move,
      ``A * exp(-(t - t_move) / tau)`` along the direction it travelled;
    * one Gaussian draw per row along the fast (x) axis — Jones & Nellist's
      scan noise, which is a property of the scan generator, not of the
      sample, and so has no y component and no memory between rows.

    Plain numpy, deliberately: this is a handful of numbers of control
    arithmetic driving the twin's own seeded generator, not a kernel array
    op. A source at its default costs nothing and draws nothing, which is
    what lets a drift-only twin keep the shot-noise stream it had.
    """
    count = int(rows)
    offsets = np.zeros((max(count, 0), 2), dtype=np.float64)
    if count <= 0:
        return offsets
    t = float(t_start_s) + np.arange(count, dtype=np.float64) * float(row_time_s)
    vx, vy = config.drift_velocity_m_per_s
    if (vx, vy) != (0.0, 0.0):
        offsets[:, 0] += float(vx) * t
        offsets[:, 1] += float(vy) * t
    if config.drift_settle_amplitude_m != 0.0 and last_stage_move is not None:
        t_move, ux, uy = last_stage_move
        decay = np.exp(-np.clip(t - float(t_move), 0.0, None) / config.drift_settle_time_s)
        offsets[:, 0] += config.drift_settle_amplitude_m * float(ux) * decay
        offsets[:, 1] += config.drift_settle_amplitude_m * float(uy) * decay
    rx, ry = config.drift_relaxing_velocity_m_per_s
    if (rx, ry) != (0.0, 0.0):
        tau = config.drift_relaxation_time_s
        elapsed = np.clip(t - float(trajectory_start_s), 0.0, None)
        travelled = tau * (1.0 - np.exp(-elapsed / tau))
        offsets[:, 0] += float(rx) * travelled
        offsets[:, 1] += float(ry) * travelled
    if config.scan_noise_rms_m > 0.0:
        if rng is None:
            raise ValueError("scan noise needs a random generator")
        offsets[:, 0] += rng.normal(0.0, config.scan_noise_rms_m, size=count)
    return offsets


def resample_rows(
    padded: Any,
    offsets_px: Any,
    pad_px: Any,
    *,
    warp: tuple[tuple[tuple[float, float], tuple[float, float]], tuple[float, float]]
    | None = None,
    xp: Any = np,
) -> Any:
    """Read the interior of a padded render, each row at its own offset.

    ``padded`` is the frame rendered on a canvas grown by ``pad_px`` pixels on
    every side — one number for both axes, or ``(pad_y, pad_x)`` when they
    were padded differently, which they usually are: drift shears along its
    own direction and scan noise never touches y at all. ``offsets_px`` is
    ``(rows, 2)`` of ``(dx, dy)`` sample displacement in pixels, one pair per
    output row. A sample displaced by ``+d`` shows, at scan coordinate ``x``,
    the content that was at ``x - d``, so output row ``r`` is read at
    ``(pad_y + r - dy_r, pad_x + c - dx_r)``, bilinearly — and the padding is
    what keeps those coordinates inside the canvas. Slow drift shears the
    raster, fast drift staggers the rows, scan noise jitters them, and no
    renderer ever learns about time.

    Coordinates are clamped into the canvas as a last resort: with the pad the
    twin computes they never reach it, and a clamp is a visibly wrong picture
    rather than an IndexError in the middle of an acquisition.

    ``warp`` is the scan's own distortion as ``((m00, m01), (m10, m11)), (ox, oy)``
    in the LOCAL (post-crop) raster coordinates this function reads: output
    pixel ``(c, r)`` is read at ``M @ (c, r) + offset`` before the row's drift
    offset is subtracted. ``None`` is the undistorted raster and reads exactly
    the coordinates it always did.
    """
    image = xp.asarray(padded, dtype=xp.float64)
    # A scalar pad or a pair; np.ndim on a python int or tuple is arithmetic
    # on a constant, not a call into the array module on data.
    pad_y, pad_x = (
        (int(pad_px), int(pad_px)) if np.ndim(pad_px) == 0 else (int(pad_px[0]), int(pad_px[1]))
    )
    height = int(image.shape[0]) - 2 * pad_y
    width = int(image.shape[1]) - 2 * pad_x
    offsets = xp.asarray(offsets_px, dtype=xp.float64).reshape(-1, 2)
    if int(offsets.shape[0]) != height:
        raise ValueError(f"{int(offsets.shape[0])} row offsets for {height} rows")
    columns = xp.arange(width, dtype=xp.float64)[None, :]
    lines = xp.arange(height, dtype=xp.float64)[:, None]
    if warp is None:
        sample_x, sample_y = columns, lines
    else:
        (m00, m01), (m10, m11) = warp[0]
        sample_x = m00 * columns + m01 * lines + float(warp[1][0])
        sample_y = m10 * columns + m11 * lines + float(warp[1][1])
    x = xp.clip(pad_x + sample_x - offsets[:, 0][:, None], 0.0, float(image.shape[1]) - 1.0)
    y = xp.clip(pad_y + sample_y - offsets[:, 1][:, None], 0.0, float(image.shape[0]) - 1.0)
    ix = xp.minimum(xp.floor(x).astype(int), int(image.shape[1]) - 2)
    iy = xp.minimum(xp.floor(y).astype(int), int(image.shape[0]) - 2)
    wx = x - ix
    wy = y - iy
    return (1.0 - wy) * ((1.0 - wx) * image[iy, ix] + wx * image[iy, ix + 1]) + wy * (
        (1.0 - wx) * image[iy + 1, ix] + wx * image[iy + 1, ix + 1]
    )


def source_blur(image: Any, fwhm_px: float, *, xp: Any = np) -> Any:
    """Blur an image with a Gaussian of ``fwhm_px`` pixels full width at half maximum.

    The standard incoherent-source treatment: a source of finite size blurs
    the picture the detector integrates. It is deliberately NOT a blur of the
    probe's intensity — that would be a different (and wrong) model of the
    same physics, and on the wave path the probe is already the kernel's.

    Sum-preserving to floating-point exactness on any frame shape: the
    separable kernel is truncated at 3 sigma (or at the frame's short side,
    whichever is narrower) and normalised afterwards, so nothing is thrown
    away once the weights are set. Circular at the frame edges, which is
    exactly how the twin's existing probe-PSF convolution behaves, so the two
    agree — and it is why a region crop must be blurred on its padded canvas,
    before the crop, rather than after it. ``fwhm_px <= 0`` returns an
    unchanged copy: a no-op still hands back an array the caller owns.
    """
    img = xp.asarray(image, dtype=xp.float64)
    sigma = float(fwhm_px) / FWHM_PER_SIGMA
    if not sigma > 0.0:
        return img.copy()
    rows, cols = int(img.shape[-2]), int(img.shape[-1])
    # The kernel is laid into a frame-sized canvas and wrapped, so it has to
    # FIT: 2*half + 1 <= the SHORT side. Clamping on the long side would let a
    # narrow band — a ScanRegion's few rows — take a kernel taller than it is,
    # and the laying-in would then keep a corner of the normalised weights and
    # throw the rest of the dose away.
    half = int(min(max(3.0 * sigma, 1.0), max((min(rows, cols) - 1) // 2, 0)))
    axis = xp.arange(-half, half + 1, dtype=xp.float64)
    line = xp.exp(-0.5 * (axis / sigma) ** 2)
    line = line / line.sum()
    kernel = xp.outer(line, line)
    size = int(kernel.shape[0])
    padded = xp.zeros((rows, cols), dtype=xp.float64)
    padded[:size, :size] = kernel
    padded = xp.roll(padded, (-half, -half), axis=(0, 1))
    out = xp.fft.irfft2(xp.fft.rfft2(img) * xp.fft.rfft2(padded), s=(rows, cols))
    return xp.clip(out, 0.0, None)


def detector_response(
    counts: Any,
    *,
    gain: float = 1.0,
    offset_counts: float = 0.0,
    readout_sigma: float = 0.0,
    rng: Any = None,
    xp: Any = np,
) -> Any:
    """``gain * counts + offset + N(0, readout_sigma)``, in counts, as float.

    The last step before the caller's clip into ``uint16``: saturation is the
    caller's, because the range belongs to the frame's dtype, not to the
    detector model. One set of numbers serves every STEM detector and camera;
    per-detector response comes from the Panther segment table.
    """
    out = xp.asarray(counts, dtype=xp.float64) * float(gain) + float(offset_counts)
    if readout_sigma > 0.0:
        if rng is None:
            raise ValueError("readout noise needs a random generator")
        out = out + rng.normal(0.0, float(readout_sigma), size=out.shape)
    return out


__all__ = ["FWHM_PER_SIGMA", "detector_response", "resample_rows", "row_offsets_m", "source_blur"]
