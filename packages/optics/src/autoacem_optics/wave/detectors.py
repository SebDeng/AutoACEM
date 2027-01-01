"""Everything a STEM detector does is an integration of the diffraction plane.

The exit-wave window's own FFT is the far field; ``θ = λ|k|`` maps its
grid to scattering angle and ``atan2(ky, kx)`` to azimuth. Annular,
segmented and pixelated detectors are three integrations of the same
pattern, so collection angles are runtime parameters and nothing about the
detector is baked into the kernel.

:func:`angles` runs out to the raw Nyquist corner of the window, past the
2/3 band limit the simulation actually represents: collection angles are the
caller's to check against ``grid.theta_max_rad(ht_v)``, and this kernel does
not clip them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .grid import Grid
from .units import wavelength_a


def diffraction_patterns(windows: Any, *, xp: Any = np) -> Any:
    """|FFT|² / W of each (…, wy, wx) window, FFT layout, Σ = 1 for a vacuum probe."""
    w = xp.asarray(windows)
    pixels = w.shape[-1] * w.shape[-2]
    spectrum = xp.fft.fft2(w, axes=(-2, -1))
    intensity = spectrum.real**2 + spectrum.imag**2
    return (intensity / pixels).astype(xp.float32, copy=False)


def angles(
    window_shape: tuple[int, int], grid: Grid, ht_v: float, *, xp: Any = np
) -> tuple[Any, Any]:
    """(theta, phi) in radians on the window's reciprocal grid, FFT layout."""
    wy, wx = window_shape
    lam = wavelength_a(ht_v)
    kx = xp.asarray(np.fft.fftfreq(wx, d=grid.dx_a))
    ky = xp.asarray(np.fft.fftfreq(wy, d=grid.dy_a))
    theta = lam * xp.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    phi = xp.arctan2(ky[:, None], kx[None, :])
    return theta, phi


def angular_pixel(window_shape: tuple[int, int], grid: Grid, ht_v: float) -> tuple[float, float]:
    """(dy, dx) radians between neighbouring pixels of that window's diffraction plane.

    The supercell fixes the reciprocal step, so a full-grid pattern is sampled
    at ``lambda / L`` per axis — **different along y and x** whenever the cell
    is not square (15 % on an a x a*sqrt(3) cell). An S-matrix window of
    ``wy x wx`` pixels at the same real-space pitch has a step ``ny/wy`` times
    coarser, which is PRISM's ``lambda f / L``.
    """
    wy, wx = int(window_shape[0]), int(window_shape[1])
    lam = wavelength_a(ht_v)
    return (lam * grid.ny / (wy * grid.ly_a), lam * grid.nx / (wx * grid.lx_a))


#: Sub-samples per axis inside one window pixel when a mask is weighted by
#: area. The weight is the fraction of the pixel's own angular rectangle
#: that falls inside the ring (and the sector), estimated at the centres of
#: an s x s grid of sub-cells: 64 points at s = 8.
#:
#: The quadrature itself converges as quadrature does — a 10 mrad ring's
#: total weight over its analytic area reads 1.00283, 1.00082, 0.99882 and
#: 1.00007 at s = 8, 16, 32, 64 on the shipped default's window — so s is a
#: cost choice and not a physics one. What no s can fix is a beam-counted
#: DENOMINATOR: ``probe.beam_indices`` lights a beam whose pixel *centre*
#: is inside the aperture, so that 120 x 120 window carries 69 beams of
#: 1/69 each where the exact 30 mrad disc holds 70.114 pixel-areas. An
#: area-weighted numerator over that count reads 70.114/69 = 1.01615 of the
#: exact ceiling, and the measured ring agrees to five digits (1.01622 at
#: s = 64). The lever on that residual is the aperture test in
#: ``beam_indices``, not this constant.
#:
#: EVEN matters: it keeps every sub-cell centre off both axes, so a
#: four-quadrant ring splits its origin pixel exactly evenly.
_MASK_SUPERSAMPLE = 8


def _pixel_angles(theta: Any) -> tuple[float, float]:
    """``(dtheta_y, dtheta_x)`` of an :func:`angles` grid, off its own corner.

    ``angles`` builds theta from ``fftfreq``, so ``theta[1, 0]`` and
    ``theta[0, 1]`` ARE the steps. Reading them here means no second source
    of truth and no extra argument threaded through every ``integrate``
    call.

    Only an :func:`angles` grid has that property, and a caller who hands
    over some other array — a constant one, say — would get a plausible
    number and a silently wrong mask, so the precondition is checked rather
    than documented.
    """
    if theta.ndim < 2 or int(theta.shape[-2]) < 2 or int(theta.shape[-1]) < 2:
        raise ValueError(
            f"an area-weighted mask needs a 2-D angle grid at least 2 x 2, got {theta.shape}; "
            "build it with angles(window_shape, grid, ht_v)"
        )
    dy, dx = float(theta[1, 0]), float(theta[0, 1])
    if not (0.0 < dy < np.inf and 0.0 < dx < np.inf):
        raise ValueError(
            f"theta[1, 0] and theta[0, 1] must be the grid's positive angular steps, "
            f"got {dy} and {dx}; build the grid with angles(window_shape, grid, ht_v)"
        )
    return dy, dx


def _pixel_axes(theta: Any, phi: Any, *, xp: Any = np) -> tuple[Any, Any]:
    """``(theta_x, theta_y)`` of every pixel centre — the inverse of :func:`angles`.

    Exact, not approximate: ``angles`` defines ``theta = lambda |k|`` and
    ``phi = atan2(ky, kx)``, so ``theta cos phi`` and ``theta sin phi`` give
    back the components it started from.
    """
    return theta * xp.cos(phi), theta * xp.sin(phi)


def _sub_cell_offsets(theta: Any) -> list[tuple[float, float]]:
    """The ``s*s`` ``(dtheta_y, dtheta_x)`` steps from a pixel centre to a sub-cell's.

    Returned as scalars and consumed one at a time, so a mask costs a few
    arrays of the window's own size however large ``s`` is. Materialising
    the whole ``(s*s, wy, wx)`` grid instead is the same arithmetic to the
    bit, but on a 480 x 480 window it peaks at 257 MB for one annulus and
    608 MB for four quadrants against 13 and 22 MB streamed — and
    ``scan_signal`` builds its masks on ``smatrix.window_shape``, which IS
    the full grid at interpolation 1. The price is 5 % on the shipped
    default's window (68 -> 71 ms for the whole seventeen-channel table).
    """
    s = _MASK_SUPERSAMPLE
    dy, dx = _pixel_angles(theta)
    steps = [(i + 0.5) / s - 0.5 for i in range(s)]
    return [(t * dy, u * dx) for t in steps for u in steps]


#: Sub-samples per camera pixel axis when the pattern is rotated onto it: nine
#: bilinear reads per camera pixel stand in for the area integral the axis
#: weights do exactly in the unrotated case.
_ROTATE_SUPERSAMPLE = 3


def _resample_rotated(
    patterns: Any,
    pixel_in: tuple[float, float],
    shape: tuple[int, int],
    pixel_out: tuple[float, float],
    rotation_rad: float,
    *,
    xp: Any = np,
) -> Any:
    """Patterns onto a camera grid whose frame is turned by ``rotation_rad``.

    Camera sub-pixel centres are rotated by ``-rotation_rad`` into the
    pattern's frame and the pattern is read there bilinearly, zero outside
    it; the ``s x s`` sub-samples of a camera pixel are averaged and scaled by
    the pixel-area ratio, so a uniform pattern gives every camera pixel the
    intensity its own area holds. Both grids are centred on the optic axis
    with pixel centres at ``(i - (n - 1) / 2) * pixel``.
    """
    p = xp.asarray(patterns)
    h, w = int(p.shape[-2]), int(p.shape[-1])
    ny, nx = shape
    s = _ROTATE_SUPERSAMPLE
    sub = (xp.arange(s, dtype=xp.float64) + 0.5) / s - 0.5
    cam_y = ((xp.arange(ny, dtype=xp.float64) - (ny - 1) / 2.0)[:, None] + sub[None, :]).reshape(-1)
    cam_x = ((xp.arange(nx, dtype=xp.float64) - (nx - 1) / 2.0)[:, None] + sub[None, :]).reshape(-1)
    theta_y = cam_y[:, None] * pixel_out[0]  # (ny*s, 1)
    theta_x = cam_x[None, :] * pixel_out[1]  # (1, nx*s)
    cos_t, sin_t = math.cos(rotation_rad), math.sin(rotation_rad)
    # crystal = R(-rho) camera
    crystal_x = cos_t * theta_x + sin_t * theta_y
    crystal_y = -sin_t * theta_x + cos_t * theta_y
    fx = crystal_x / pixel_in[1] + (w - 1) / 2.0
    fy = crystal_y / pixel_in[0] + (h - 1) / 2.0
    x0 = xp.floor(fx)
    y0 = xp.floor(fy)
    tx = fx - x0
    ty = fy - y0
    x0 = x0.astype(int)
    y0 = y0.astype(int)
    out = xp.zeros(p.shape[:-2] + (ny * s, nx * s), dtype=xp.float64)
    for dy, wy_ in ((0, 1.0 - ty), (1, ty)):
        yy = y0 + dy
        inside_y = (yy >= 0) & (yy < h)
        for dx, wx_ in ((0, 1.0 - tx), (1, tx)):
            xx = x0 + dx
            inside = inside_y & (xx >= 0) & (xx < w)
            yc = xp.clip(yy, 0, h - 1)
            xc = xp.clip(xx, 0, w - 1)
            out = out + p[..., yc, xc] * (wy_ * wx_ * inside)
    area_ratio = (pixel_out[0] * pixel_out[1]) / (pixel_in[0] * pixel_in[1])
    return out.reshape(p.shape[:-2] + (ny, s, nx, s)).mean(axis=(-3, -1)) * area_ratio


def _axis_weights(n_out: int, pixel_out: float, n_in: int, pixel_in: float, *, xp: Any = np) -> Any:
    """(n_out, n_in) weights taking one axis of a pattern onto a camera's axis.

    Both grids are centred on the optic axis. Where the camera's pixel is the
    coarser one each output pixel collects the overlapping *fraction* of every
    source cell, so the intensity is conserved exactly and nothing aliases;
    where it is the finer one the source is interpolated linearly and scaled
    by the pixel-area ratio, so the total is conserved in the interior too.
    Deciding per axis matters: the pattern's own pixel differs along y and x.
    """
    out_centres = (xp.arange(n_out, dtype=xp.float64) - (n_out - 1) / 2.0) * pixel_out
    in_centres = (xp.arange(n_in, dtype=xp.float64) - (n_in - 1) / 2.0) * pixel_in
    if pixel_out >= pixel_in:
        lo_out = (out_centres - pixel_out / 2.0)[:, None]
        hi_out = (out_centres + pixel_out / 2.0)[:, None]
        lo_in = (in_centres - pixel_in / 2.0)[None, :]
        hi_in = (in_centres + pixel_in / 2.0)[None, :]
        overlap = xp.clip(xp.minimum(hi_out, hi_in) - xp.maximum(lo_out, lo_in), 0.0, None)
        return overlap / pixel_in
    fractional = (out_centres[:, None] - in_centres[None, :]) / pixel_in
    return xp.clip(1.0 - xp.abs(fractional), 0.0, None) * (pixel_out / pixel_in)


@dataclass(frozen=True)
class Annular:
    """One annulus, weighted by the area of each pixel that falls inside it.

    PRISM evaluates the exit wave on an ``L/f`` window, so the window's
    diffraction pixel is ``lambda f / L`` — 6.6 mrad at the shipped default
    — and a boolean mask that keeps a pixel whose *centre* is inside a
    10 mrad ring is wrong by a whole pixel at the edge. The weight is the
    fraction of the pixel that is inside instead (DESIGN §3.15).
    """

    inner_rad: float
    outer_rad: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.inner_rad < self.outer_rad:
            raise ValueError(f"need 0 <= inner < outer, got {self.inner_rad}, {self.outer_rad}")

    @property
    def channels(self) -> int:
        """Signals this detector contributes to a stack: one."""
        return 1

    def weights(self, theta: Any, phi: Any, *, xp: Any = np) -> Any:
        """``(wy, wx)`` float32 area fraction of every pixel inside the annulus.

        Accumulated one sub-cell at a time. Every weight is a count over
        ``s*s``, and both are exact in float32, so streaming gives the same
        bits as summing a materialised ``(s*s, wy, wx)`` grid would.
        """
        tx, ty = _pixel_axes(theta, phi, xp=xp)
        offsets = _sub_cell_offsets(theta)
        inside = xp.zeros(tx.shape, dtype=xp.float32)
        for offset_y, offset_x in offsets:
            sub_x = tx + offset_x
            sub_y = ty + offset_y
            sub_theta = xp.sqrt(sub_x * sub_x + sub_y * sub_y)
            inside += (sub_theta >= self.inner_rad) & (sub_theta < self.outer_rad)
        return inside / np.float32(len(offsets))

    def integrate(self, patterns: Any, theta: Any, phi: Any, *, xp: Any = np) -> Any:
        weights = self.weights(theta, phi, xp=xp)
        return (xp.asarray(patterns) * weights).sum(axis=(-2, -1))


@dataclass(frozen=True)
class Segmented:
    """``count`` equal azimuthal sectors of one annulus, area-weighted.

    Sectors are numbered from ``azimuth_rad``, counter-clockwise unless
    ``clockwise`` — both are properties of the metal that differ between
    instruments, which is why they are arguments and not conventions. Sector 0 spans
    ``[azimuth, azimuth + 2*pi/count)`` counter-clockwise and
    ``(azimuth - 2*pi/count, azimuth]`` clockwise: the same leading edge,
    walked the other way, which is what ``config.RingGeometry`` means by
    ``clockwise`` for its 1-based segment index.

    The origin pixel has no azimuth (``atan2(0, 0)`` is 0, not undefined),
    so when the radial band reaches in to zero its area is split evenly
    across every sector rather than handed to whichever one owns azimuth 0.
    An even ``_MASK_SUPERSAMPLE`` already lands that way whenever ``count``
    divides ``s*s``; the rule below makes it exact for every count. The
    sectors therefore still sum to the annular total, and a differential
    signal built from them — DPC, centre of mass — is identically zero in
    vacuum instead of carrying a bias proportional to the unscattered beam.
    """

    count: int
    inner_rad: float
    outer_rad: float
    azimuth_rad: float = 0.0
    clockwise: bool = False

    def __post_init__(self) -> None:
        if self.count < 2:
            raise ValueError("a segmented detector needs at least two segments")
        if not 0.0 <= self.inner_rad < self.outer_rad:
            raise ValueError("need 0 <= inner < outer")

    @property
    def channels(self) -> int:
        """Signals this detector contributes to a stack: one per sector."""
        return self.count

    def weights(self, theta: Any, phi: Any, *, xp: Any = np) -> Any:
        """``(count, wy, wx)`` float32: each pixel's area fraction per sector.

        Accumulated one sub-cell at a time, for the reason
        :func:`_sub_cell_offsets` gives, and bit-identical to summing a
        materialised grid because every weight is a count over ``s*s``.
        """
        tx, ty = _pixel_axes(theta, phi, xp=xp)
        offsets = _sub_cell_offsets(theta)
        width = 2.0 * np.pi / self.count
        shape = (int(theta.shape[-2]), int(theta.shape[-1]))
        out = xp.zeros((self.count, *shape), dtype=xp.float32)
        total = xp.zeros(shape, dtype=xp.float32)
        for offset_y, offset_x in offsets:
            sub_x = tx + offset_x
            sub_y = ty + offset_y
            sub_theta = xp.sqrt(sub_x * sub_x + sub_y * sub_y)
            radial = (sub_theta >= self.inner_rad) & (sub_theta < self.outer_rad)
            total += radial
            sub_phi = xp.arctan2(sub_y, sub_x)
            turn = self.azimuth_rad - sub_phi if self.clockwise else sub_phi - self.azimuth_rad
            sector = xp.floor((turn % (2.0 * np.pi)) / width).astype(int) % self.count
            for s in range(self.count):
                out[s] += radial & (sector == s)
        out /= np.float32(len(offsets))
        origin = theta == 0.0
        if bool(xp.any(origin)):
            total /= np.float32(len(offsets))
            out[:, origin] = total[origin] / self.count
        return out

    def integrate(self, patterns: Any, theta: Any, phi: Any, *, xp: Any = np) -> Any:
        weights = self.weights(theta, phi, xp=xp)
        return xp.tensordot(xp.asarray(patterns), weights, axes=([-2, -1], [-2, -1]))


@dataclass(frozen=True)
class Pixelated:
    max_angle_rad: float

    def __post_init__(self) -> None:
        if self.max_angle_rad <= 0.0:
            raise ValueError(f"max_angle_rad must be positive, got {self.max_angle_rad}")

    def crop(self, patterns: Any, theta: Any, *, xp: Any = np) -> Any:
        """The fftshifted patterns cropped to the square bounding the max-angle disc."""
        p = xp.fft.fftshift(xp.asarray(patterns), axes=(-2, -1))
        t = xp.fft.fftshift(theta)
        wy, wx = t.shape
        inside = t <= self.max_angle_rad
        ys, xs = xp.nonzero(inside)
        half = int(
            max(
                wy // 2 - int(ys.min()),
                int(ys.max()) - wy // 2,
                wx // 2 - int(xs.min()),
                int(xs.max()) - wx // 2,
            )
        )
        half = min(half, wy // 2 - 1, wx // 2 - 1)
        return p[..., wy // 2 - half : wy // 2 + half + 1, wx // 2 - half : wx // 2 + half + 1]

    def resample(
        self,
        patterns: Any,
        pixel_rad: tuple[float, float],
        shape: tuple[int, int],
        *,
        max_angle_rad: float | None = None,
        rotation_rad: float = 0.0,
        xp: Any = np,
    ) -> tuple[Any, tuple[float, float]]:
        """A cropped, fftshifted pattern onto a camera's own pixel grid.

        ``rotation_rad`` is the angle the pattern's frame is turned by
        relative to the camera's: a crystal rotated by ``rho`` about the optic
        axis puts its diffraction pattern on the camera rotated by ``rho``
        too, while the kernel computes the pattern in the crystal's own frame.
        Nonzero, the camera is sampled on its own pixel centres rotated by
        ``-rho`` into the pattern's frame (``crystal = R(-rho) camera``, the
        same convention the twin's ``points_to_crystal_a`` uses), bilinearly,
        with each camera pixel supersampled ``_ROTATE_SUPERSAMPLE`` squared
        times and scaled by the pixel-area ratio so the intensity is
        conserved. Zero takes the exact area-weighted path below, byte for
        byte what it was.

        ``patterns`` are (…, h, w) as :meth:`crop` returns them, ``pixel_rad``
        is their own ``(dy, dx)`` angular pixel (:func:`angular_pixel`), and
        ``shape`` is the camera's ``(ny, nx)``. The target grid is centred on
        the optic axis and spans ``+/- max_angle`` (the detector's own by
        default), so the camera's pixel is ``2 * max_angle / n`` per axis.

        Returns the resampled patterns and that camera pixel. Both numbers
        belong on a frame's record: a pattern sampled at ``lambda / L`` and
        binned onto a camera says something different about resolution than
        one interpolated up to it, and only the pair says which happened.

        ``+/- max_angle`` are the outer pixel *edges*, not sample points, so
        an even ``n`` puts no pixel on the optic axis at all: at ``n = 128``
        the axis falls between pixels 63 and 64 and index ``n // 2`` sits half
        a pixel off it. Build an angle axis as ``(i - (n - 1) / 2) * pixel``,
        which is what the weights use — never as an fftshift centre.

        The weights are a matrix per axis, so two chained matmuls do the whole
        stack, binning is exact, and a CuPy ``xp`` needs no other code path.
        Two matmuls and not one three-operand ``einsum``: numpy's ``einsum``
        defaults to ``optimize=False`` and evaluates the whole
        ``b * ny * h * w * nx`` sum, which is four orders of magnitude slower
        here — 6.3 s against 0.6 ms on a 4 x 241 x 241 stack onto 128 x 128.
        """
        p = xp.asarray(patterns)
        ny, nx = int(shape[0]), int(shape[1])
        if ny < 1 or nx < 1:
            raise ValueError(f"camera shape must be positive, got {shape}")
        max_angle = self.max_angle_rad if max_angle_rad is None else float(max_angle_rad)
        if max_angle <= 0.0:
            raise ValueError(f"max_angle_rad must be positive, got {max_angle}")
        source_y, source_x = float(pixel_rad[0]), float(pixel_rad[1])
        if not (source_y > 0.0 and source_x > 0.0):
            raise ValueError(f"the pattern's angular pixel must be positive, got {pixel_rad}")
        out_y = 2.0 * max_angle / ny
        out_x = 2.0 * max_angle / nx
        if float(rotation_rad) != 0.0:
            rotated = _resample_rotated(
                p, (source_y, source_x), (ny, nx), (out_y, out_x), float(rotation_rad), xp=xp
            )
            return rotated.astype(xp.float32, copy=False), (out_y, out_x)
        wy = _axis_weights(ny, out_y, int(p.shape[-2]), source_y, xp=xp)
        wx = _axis_weights(nx, out_x, int(p.shape[-1]), source_x, xp=xp)
        resampled = (wy @ p) @ wx.T  # (…, ny, w) then (…, ny, nx)
        return resampled.astype(xp.float32, copy=False), (out_y, out_x)


__all__ = ["Annular", "Pixelated", "Segmented", "angles", "angular_pixel", "diffraction_patterns"]
