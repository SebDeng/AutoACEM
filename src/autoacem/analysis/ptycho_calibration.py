"""What a real 4D scan has to say for itself before it is reconstructed.

A twin export carries its calibration (``data/empad_export``); a camera's raw
file carries counts. The readings that close the gap are each a pure function
over the patterns, needing no lattice and no truth:

* :func:`fit_disc` — the bright-field disc's radius and centre on the mean
  pattern. With the aperture known the radius IS the angular pixel
  (:func:`angular_pixel_from_disc`), worth measuring at each high tension; the
  centre is where the optic axis fell on the camera.
* :func:`com_field` and :func:`fit_rotation` — the camera frame's rotation
  against the scan, and whether it is mirrored, from the centre of mass of
  every pattern: a thin specimen's centre-of-mass field is the gradient of
  its phase, so it is curl-free only when the camera's axes are turned onto
  the scan's (Savitzky et al., Microsc. Microanal. 27, 712 (2021), the
  py4DSTEM method). The 180-degree ambiguity of a curl is settled by the
  divergence: an atom attracts the beam, so the field converges on it.
* :func:`band_power` and :func:`pick_defocus_sign` — which sign of the
  displayed defocus the column means. SSB with the right ``chi`` adds a
  trotter's pixels coherently and with the wrong one it scatters them, so the
  sign that leaves more power in the lattice band is the column's. The same
  power also rates a camera rotation — on a twin scan of MAPbI3 (300 kV,
  30 mrad, C1 7 nm) 3 degrees off cost 14 % of it and 10 degrees 78 % — which
  makes SSB the arbiter and the centre-of-mass fit the witness: on a 3.8 nm
  MAPbI3 slab the field is dynamical, its curl never falls below half its size
  in any orientation, and the divergence's skew is nil, so :func:`fit_rotation`
  is decisive only on a thin specimen. The one thing band power cannot tell — a
  180-degree turn read with the opposite defocus is the exact conjugate, the
  negated phase — :func:`skewness` does.
* :func:`counting_advised` and :func:`dose_e_per_a2` — whether the counts
  should be rounded to electrons (``ssb.count_electrons``: below half an
  electron per bright-field pixel, never above a few) and what dose the
  scan spent.

The conventions match ``analysis/ssb.py``: arrays are ``(ny, nx, ky, kx)``,
rows are ``y``, and the angle :func:`fit_rotation` returns is the
``camera_rotation_rad`` :func:`ssb_reconstruct` takes, pinned end to end by a
test that turns a twin scan's frames and reads them back.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .ssb import SSBResult, camera_angles

#: Rounding counts to electrons starts to bias a trotter sum above a few
#: electrons per PIXEL (``ssb.count_electrons``); half of one is the advice line.
COUNTING_LIMIT_E_PER_PIXEL = 0.5


@dataclass(frozen=True)
class DiscFit:
    """The bright-field disc on a mean pattern: half-maximum radius and centroid."""

    radius_px: float
    #: ``(y, x)`` in pixel indices; an even camera's axis sits at ``(n - 1) / 2``.
    centre_px: tuple[float, float]
    threshold: float
    background: float
    plateau: float
    pixels: int

    def centre_offset_px(self, shape: tuple[int, int]) -> tuple[float, float]:
        """How far the disc's centroid sits from the camera's geometric centre, ``(dy, dx)``."""
        ny, nx = int(shape[0]), int(shape[1])
        return (self.centre_px[0] - (ny - 1) / 2.0, self.centre_px[1] - (nx - 1) / 2.0)


@dataclass(frozen=True)
class RotationFit:
    """The camera frame against the scan frame, from the centre-of-mass field."""

    #: The ``camera_rotation_rad`` for :func:`ssb_reconstruct`, in degrees.
    rotation_deg: float
    #: Whether the field only becomes curl-free once its ``y`` component is negated:
    #: the camera is mirrored relative to what the caller assumed.
    flipped: bool
    #: Curl RMS over the field's RMS at the best angle, and at the best angle of
    #: the other mirror state — the second over the first says how sure the call is.
    curl_ratio: float
    other_curl_ratio: float
    #: Skewness of the divergence at the chosen angle: negative where atoms are sinks.
    divergence_skew: float
    #: The curl ratio at every angle tried, for the record.
    angles_deg: np.ndarray
    curl_ratios: np.ndarray

    @property
    def rotation_rad(self) -> float:
        return math.radians(self.rotation_deg)


def pacbed(patterns: np.ndarray) -> np.ndarray:
    """The mean pattern over every probe position, float64 ``(ky, kx)``."""
    data = np.asarray(patterns)
    if data.ndim != 4:
        raise ValueError(f"patterns must be (ny, nx, ky, kx), got {data.shape}")
    total = np.zeros(data.shape[2:], dtype=np.float64)
    for row in data:  # one scan row at a time keeps a 128-square set out of float64
        total += row.sum(axis=0, dtype=np.float64)
    return total / float(data.shape[0] * data.shape[1])


def fit_disc(mean_pattern: np.ndarray, *, top_percentile: float = 99.5) -> DiscFit:
    """The bright-field disc's half-maximum radius and centroid.

    The background is the median beyond the inscribed circle (the corners no
    disc reaches), the plateau the ``top_percentile`` of the pattern — inside
    any disc that covers under half a percent of the frame — and the disc is
    everything above the midpoint. Its area gives the radius and its first
    moment the centre, both to a fraction of a pixel on a disc of any edge.
    """
    image = np.asarray(mean_pattern, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"a mean pattern is 2-D, got shape {image.shape}")
    ny, nx = image.shape
    yy, xx = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(yy - (ny - 1) / 2.0, xx - (nx - 1) / 2.0)
    corners = image[radius > 0.5 * min(ny, nx)]
    background = float(np.median(corners)) if corners.size else float(image.min())
    plateau = float(np.percentile(image, top_percentile))
    if not plateau > background:
        raise ValueError("no bright-field disc: the pattern's top is not above its corners")
    threshold = background + 0.5 * (plateau - background)
    mask = image > threshold
    pixels = int(mask.sum())
    if pixels < 4:
        raise ValueError(f"the disc covers {pixels} pixels above half maximum; nothing to fit")
    weight = float(pixels)
    centre = (float((yy * mask).sum() / weight), float((xx * mask).sum() / weight))
    return DiscFit(
        radius_px=math.sqrt(pixels / math.pi),
        centre_px=centre,
        threshold=threshold,
        background=background,
        plateau=plateau,
        pixels=pixels,
    )


def angular_pixel_from_disc(fit: DiscFit, aperture_rad: float) -> float:
    """The camera's angular pixel, radians, from a disc of a known convergence semi-angle."""
    if not float(aperture_rad) > 0.0:
        raise ValueError(f"aperture_rad must be positive, got {aperture_rad}")
    return float(aperture_rad) / fit.radius_px


def com_field(
    patterns: np.ndarray, angular_pixel_rad: float | tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """``(com_y, com_x)`` of every pattern in radians, each ``(ny, nx)``, on the camera's axes.

    A pattern with no counts reads zero rather than dividing by it.
    """
    data = np.asarray(patterns)
    if data.ndim != 4:
        raise ValueError(f"patterns must be (ny, nx, ky, kx), got {data.shape}")
    pixel = (
        (angular_pixel_rad, angular_pixel_rad)
        if np.isscalar(angular_pixel_rad)
        else tuple(angular_pixel_rad)
    )
    theta_y, theta_x = camera_angles(data.shape[2:], (float(pixel[0]), float(pixel[1])))
    ny, nx = data.shape[:2]
    com_y = np.zeros((ny, nx), dtype=np.float64)
    com_x = np.zeros((ny, nx), dtype=np.float64)
    for iy in range(ny):
        block = np.asarray(data[iy], dtype=np.float64)  # (nx, ky, kx)
        total = block.sum(axis=(1, 2))
        safe = np.where(total > 0.0, total, 1.0)
        com_y[iy] = np.where(total > 0.0, (block.sum(axis=2) @ theta_y) / safe, 0.0)
        com_x[iy] = np.where(total > 0.0, (block.sum(axis=1) @ theta_x) / safe, 0.0)
    return com_y, com_x


def _curl_and_divergence(field_y: np.ndarray, field_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dfy_dy, dfy_dx = np.gradient(field_y)
    dfx_dy, dfx_dx = np.gradient(field_x)
    return dfy_dx - dfx_dy, dfx_dx + dfy_dy


def skewness(values: np.ndarray) -> float:
    """The third standardised moment; zero for a flat or symmetric distribution.

    On an SSB phase image it tells ``phi`` from ``-phi``: atoms are sparse
    positive peaks on a flat background, so the linear phase is skewed
    positive and its negative is not. That settles the one ambiguity SSB's
    own band power cannot — a camera turned by 180 degrees read with the
    opposite defocus gives EXACTLY the negated spectrum (the conjugate side
    band), the same power and the opposite sign; pinned in ``tests/test_ssb``.
    The offset-corrected phase does NOT keep this property (the offset turns
    the two conjugates differently), so the test is made on the linear phase.
    """
    data = np.asarray(values, dtype=np.float64).ravel()
    centred = data - data.mean()
    sigma = float(np.sqrt(np.mean(centred**2)))
    return float(np.mean(centred**3) / sigma**3) if sigma > 0.0 else 0.0


_skew = skewness


def fit_rotation(com_y: np.ndarray, com_x: np.ndarray, *, step_deg: float = 1.0) -> RotationFit:
    """The angle that turns the centre-of-mass field curl-free, and whether it had to be mirrored.

    Every angle from 0 to 360 in ``step_deg`` is tried on the field as given
    and on the field with ``y`` negated; the angle with the smallest curl (RMS,
    over the field's own RMS) wins, and of the two angles 180 degrees apart
    that share a curl, the one whose divergence is skewed negative — atoms
    draw the beam in, so the field converges on them. ``flipped`` says the
    mirrored field won. Needs a field with structure: a flat one fits nothing.
    """
    fy = np.asarray(com_y, dtype=np.float64)
    fx = np.asarray(com_x, dtype=np.float64)
    if fy.shape != fx.shape or fy.ndim != 2 or min(fy.shape) < 4:
        raise ValueError(f"a centre-of-mass field is two (ny, nx) arrays of at least 4 x 4, got {fy.shape}")
    fy = fy - fy.mean()
    fx = fx - fx.mean()
    scale = float(np.sqrt(np.mean(fy**2 + fx**2)))
    if not scale > 0.0:
        raise ValueError("the centre-of-mass field is flat; no rotation to fit")
    if not 0.0 < float(step_deg) <= 90.0:
        raise ValueError(f"step_deg is within (0, 90], got {step_deg}")
    angles = np.arange(0.0, 360.0, float(step_deg))
    best: tuple[float, float, bool, float] | None = None  # curl ratio, angle, flipped, skew
    ratios: dict[bool, np.ndarray] = {}
    for flipped in (False, True):
        sy = -fy if flipped else fy
        ratio = np.empty(len(angles))
        skews = np.empty(len(angles))
        for index, angle in enumerate(angles):
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            ty = fx * s + sy * c
            tx = fx * c - sy * s
            curl, divergence = _curl_and_divergence(ty, tx)
            ratio[index] = float(np.sqrt(np.mean(curl**2))) / scale
            skews[index] = _skew(divergence)
        ratios[flipped] = ratio
        # A curl is the same 180 degrees on; the divergence tells the two apart.
        first = int(np.argmin(ratio))
        antipode = int(np.argmin(np.abs((angles - angles[first] - 180.0 + 180.0) % 360.0 - 180.0)))
        chosen = min((first, antipode), key=lambda i: (skews[i], ratio[i]))
        entry = (float(ratio[chosen]), float(angles[chosen]), flipped, float(skews[chosen]))
        if best is None or entry[0] < best[0]:
            best = entry
    assert best is not None
    other = float(ratios[not best[2]].min())
    return RotationFit(
        rotation_deg=best[1],
        flipped=best[2],
        curl_ratio=best[0],
        other_curl_ratio=other,
        divergence_skew=best[3],
        angles_deg=angles,
        curl_ratios=ratios[best[2]],
    )


def band_power(result: SSBResult, *, low_fraction: float = 0.2, high_fraction: float = 1.0) -> float:
    """Power of the reconstructed spectrum between two fractions of the SSB cutoff, zero frequency excluded."""
    if not 0.0 <= float(low_fraction) < float(high_fraction) <= 1.0:
        raise ValueError(f"fractions are 0 <= low < high <= 1, got {low_fraction}, {high_fraction}")
    ny, nx = result.shape
    qy = np.fft.fftfreq(ny, d=result.pixel_a[0])
    qx = np.fft.fftfreq(nx, d=result.pixel_a[1])
    radius = np.hypot(qy[:, None], qx[None, :])
    band = (radius >= low_fraction * result.cutoff_inv_a) & (radius <= high_fraction * result.cutoff_inv_a)
    band[0, 0] = False
    return float(np.sum(np.abs(result.object_fourier[band]) ** 2))


def pick_defocus_sign(results: Mapping[float, SSBResult]) -> tuple[float, dict[float, float]]:
    """The candidate defocus (metres) whose SSB keeps the most band power, and every candidate's power."""
    if not results:
        raise ValueError("no candidates to pick from")
    powers = {float(c1): band_power(result) for c1, result in results.items()}
    return max(powers, key=lambda c1: powers[c1]), powers


def counting_advised(
    electrons_per_pattern: float, bright_field_pixels: int, *, limit_e_per_pixel: float = COUNTING_LIMIT_E_PER_PIXEL
) -> bool:
    """Whether the counts are sparse enough to round to electrons before a reconstruction."""
    if int(bright_field_pixels) <= 0:
        raise ValueError("a bright-field disc has pixels")
    return float(electrons_per_pattern) / int(bright_field_pixels) < float(limit_e_per_pixel)


def dose_e_per_a2(electrons_per_pattern: float, step_a: float | tuple[float, float]) -> float:
    """The dose a raster of ``step_a`` spends per scan, electrons per square ångström."""
    step = (step_a, step_a) if np.isscalar(step_a) else tuple(step_a)
    area = float(step[0]) * float(step[1])
    if not area > 0.0:
        raise ValueError(f"step_a must be positive, got {step_a}")
    return float(electrons_per_pattern) / area


__all__ = [
    "COUNTING_LIMIT_E_PER_PIXEL",
    "DiscFit",
    "RotationFit",
    "angular_pixel_from_disc",
    "band_power",
    "com_field",
    "counting_advised",
    "dose_e_per_a2",
    "fit_disc",
    "fit_rotation",
    "pacbed",
    "pick_defocus_sign",
    "skewness",
]
