"""The rulers: what a HAADF frame says about focus. Pure NumPy, no column, no state.

**The rings.** Out of focus by ``df``, a probe of semi-angle ``alpha`` lands on the specimen as a disc of
radius ``R = alpha * |df|``. HAADF is incoherent, so a frame is the specimen convolved with that disc, and
its power spectrum is the specimen's times ``[2 J1(2 pi k R) / (2 pi k R)]**2``, with zeros at
``k = 0.610/R, 1.117/R``. One frame gives ``|df|`` at best. Two frames a known step apart give the sign
too (:func:`pair_offset`): the specimen's spectrum is common to both, so it is solved for rather than
assumed, and no reference image is needed.

**The far tie.** Far from focus both frames are smooth. With the specimen free, "both equally blurred,
focus half way between them" fits as well as the truth. A specimen known to show texture when in focus
breaks the tie: a frame with no texture in the band cannot be within a radius of focus, so those
hypotheses are dropped. The radius has to exceed half the step, and the threshold has to sit above the
area's floor. On Pt at 120 kx, at a 0.4 um step, a 0.2 um radius left the tie standing, and on one area the
floor reached 1.05, so a threshold of 1.0 did too.

**The sweep's ruler.** :func:`sharpness` is the band-pass spread over the mean, with saturated pixels left
out. It says sharper or blurrier and nothing about how far, and it needs no calibration at all. That is
why it is the second opinion: the two rulers share no number.

The method of :func:`pair_offset` and :func:`ring_spectrum` is pinned to recorded readings of real frames
(``tests/data/expected.json``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# -- the disc ---------------------------------------------------------------------------------------

#: J1 by the classic rational approximation for |x| < 8 and its asymptotic form beyond (Hart et al.,
#: Computer Approximations, 1968); absolute error about 1e-8. It keeps SciPy out of the core.
_J1_NUM = (72362614232.0, -7895059235.0, 242396853.1, -2972611.439, 15704.48260, -30.16036606)
_J1_DEN = (144725228442.0, 2300535178.0, 18583304.74, 99447.43394, 376.9991397, 1.0)
_J1_P = (1.0, 0.183105e-2, -0.3516396496e-4, 0.2457520174e-5, -0.240337019e-6)
_J1_Q = (0.04687499995, -0.2002690873e-3, 0.8449199096e-5, -0.88228987e-6, 0.105787412e-6)


def _poly(coefficients: tuple[float, ...], x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    for c in reversed(coefficients):
        out = out * x + c
    return out


def bessel_j1(x: np.ndarray | float) -> np.ndarray:
    """The Bessel function of the first kind, order one, elementwise."""
    arr = np.asarray(x, dtype=np.float64)
    ax = np.abs(arr)
    out = np.empty_like(ax)
    small = ax < 8.0
    xs = arr[small]
    y = xs * xs
    out[small] = xs * _poly(_J1_NUM, y) / _poly(_J1_DEN, y)
    xl = ax[~small]
    if xl.size:
        z = 8.0 / xl
        y = z * z
        phase = xl - 2.356194491
        value = np.sqrt(0.636619772 / xl) * (
            np.cos(phase) * _poly(_J1_P, y) - z * np.sin(phase) * _poly(_J1_Q, y)
        )
        out[~small] = np.sign(arr[~small]) * value
    return out


def disc_transfer(k_inv_m: np.ndarray, radius_m: np.ndarray) -> np.ndarray:
    """Power transfer of a uniform disc, ``(len(radius), len(k))``: one row per candidate radius."""
    k = np.asarray(k_inv_m, dtype=np.float64)
    r = np.atleast_1d(np.asarray(radius_m, dtype=np.float64))
    x = 2.0 * np.pi * np.outer(r, k)
    safe = np.where(np.abs(x) < 1e-9, 1e-9, x)
    return (2.0 * bessel_j1(safe) / safe) ** 2


@dataclass(frozen=True)
class RingCalibration:
    """Disc radius against distance from focus, along one axis.

    ``R = sqrt(max(slope * |offset| + intercept, 0)**2 + core**2)``. The slope is the convergence angle as
    that axis sees it: ``alpha * c`` for the objective, where c is physical over displayed defocus, and
    ``alpha`` times the stage's motion per unit of read-back for Z. It cannot be derived from an aperture
    setting, which is why it is a number in the profile.
    """

    slope: float
    intercept_m: float = 0.0
    core_m: float = 0.0

    def radius_m(self, offset_m: np.ndarray | float) -> np.ndarray:
        offset = np.abs(np.asarray(offset_m, dtype=np.float64))
        linear = np.maximum(self.slope * offset + self.intercept_m, 0.0)
        return np.sqrt(linear**2 + self.core_m**2)


# -- the spectrum -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RingSpectrum:
    """One frame's azimuthally averaged power spectrum, in contrast units.

    Radial bins are one FFT pixel wide. ``noise`` is the white floor: the mean of the outermost bins,
    where a defocused frame holds nothing but noise. Near focus at a low magnification the specimen
    reaches those bins too and this overestimates the floor, which the fits do not need.
    """

    k_inv_m: np.ndarray
    power: np.ndarray
    noise: float
    pixel_m: float

    @property
    def signal(self) -> np.ndarray:
        return self.power - self.noise

    def band(self, band_inv_m: tuple[float, float]) -> np.ndarray:
        """The bins inside ``[lo, hi)``, never the two lowest: the window's own leakage lives there."""
        lo, hi = band_inv_m
        index = np.arange(self.k_inv_m.size)
        return (index >= 2) & (self.k_inv_m >= lo) & (self.k_inv_m < hi)


def ring_index(n: int) -> np.ndarray:
    """The ring, in steps of ``1/n`` per pixel, that each FFT sample of an ``n`` px frame falls in.

    Taken from whole numbers. ``floor(hypot(fx, fy) * n)`` put a sample whose radius is a whole number on
    either side of a ring's edge, by the last bit of the platform's ``hypot``, unless ``n`` is a power of two.
    """
    k = np.rint(np.fft.fftfreq(n) * n)
    return np.floor(np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)).astype(int)


def ring_spectrum(image: np.ndarray, pixel_m: float, *, noise_from: float = 0.8) -> RingSpectrum:
    """A square frame's :class:`RingSpectrum`. Normalised by its mean, so dose does not enter."""
    a = np.asarray(image, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 16:
        raise ValueError(f"a ring spectrum needs a square frame of at least 16 px, got {a.shape}")
    if not pixel_m > 0.0:
        raise ValueError(f"the pixel size must be positive, got {pixel_m}")
    mean = float(a.mean())
    if not mean > 0.0:
        raise ValueError("the frame's mean is not positive: no signal to normalise by")
    n = a.shape[0]
    contrast = a / mean - 1.0
    window = np.outer(np.hanning(n), np.hanning(n))
    power = np.abs(np.fft.fft2((contrast - contrast.mean()) * window)) ** 2 / float((window**2).sum())
    index = ring_index(n).ravel()
    keep = index < n // 2
    counts = np.bincount(index[keep], minlength=n // 2)
    sums = np.bincount(index[keep], weights=power.ravel()[keep], minlength=n // 2)
    radial = sums / np.maximum(counts, 1)
    k = (np.arange(n // 2) + 0.5) / (n * pixel_m)
    outer = np.arange(n // 2) >= int(noise_from * (n // 2))
    return RingSpectrum(
        k_inv_m=k, power=radial, noise=float(radial[outer].mean()), pixel_m=float(pixel_m)
    )


def texture_snr(spectrum: RingSpectrum, band_inv_m: tuple[float, float]) -> float:
    """Mean signal over noise in a band: the specimen's texture, if it shows.

    A disc a few nanometres wide takes it back to the floor, so this says whether the frame can be near
    focus at all. Its level is the specimen's, at that dose and magnification, not the column's.
    """
    mask = spectrum.band(band_inv_m)
    if not mask.any():
        raise ValueError(
            f"the band {band_inv_m[0] * 1e-9:.3f}-{band_inv_m[1] * 1e-9:.3f} 1/nm has no bins in this "
            f"frame (Nyquist {spectrum.k_inv_m[-1] * 1e-9:.3f} 1/nm)"
        )
    return float(np.mean(spectrum.signal[mask] / spectrum.noise))


# -- two frames -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairEstimate:
    """Where focus is, from two frames ``step_m`` apart along one axis.

    ``offset_m`` is frame A's signed offset from focus, so focus sits at ``position_of_A - offset_m``.
    ``at_edge`` means the best hypothesis sat on the end of the search: focus is further than it looks,
    and the number is a bound, not a measurement. ``margin`` is reported and not judged: measured, valid
    far pairs sit at 1.02-1.22 and a featureless view at 1.00-1.09, so no threshold separates them.
    """

    offset_m: float
    step_m: float
    radius_a_m: float
    radius_b_m: float
    margin: float
    at_edge: bool
    texture_a: float | None
    texture_b: float | None


def pair_offset(
    a: RingSpectrum,
    b: RingSpectrum,
    *,
    step_m: float,
    calibration: RingCalibration,
    span_m: float,
    resolution_m: float,
    band_inv_m: tuple[float, float],
    texture_band_inv_m: tuple[float, float] | None = None,
    texture_threshold: float = 0.5,
    texture_radius_m: float = 0.0,
) -> PairEstimate:
    """Frame A's signed offset from focus, from A and from B = A moved by ``step_m``.

    For each hypothesis ``h`` (A's offset, over ``+-span_m``), the two discs are ``R(h)`` and
    ``R(h + step)``. The specimen's spectrum is whatever fits both best, solved per bin by least squares
    with relative weights, and ``h`` is scored by what is left over. The whole assumption is one specimen
    spectrum: one area, one magnification and pixel count, within a few seconds.
    """
    if a.k_inv_m.shape != b.k_inv_m.shape or not np.isclose(a.pixel_m, b.pixel_m, rtol=1e-6):
        raise ValueError("the two frames must share one pixel grid")
    if step_m == 0.0 or not resolution_m > 0.0 or not span_m > resolution_m:
        raise ValueError("a pair needs a nonzero step and span > resolution > 0")
    mask = a.band(band_inv_m)
    if mask.sum() < 4:
        raise ValueError(
            f"fewer than four bins in the band {band_inv_m[0] * 1e-9:.3f}-{band_inv_m[1] * 1e-9:.3f} "
            f"1/nm (Nyquist {a.k_inv_m[-1] * 1e-9:.3f} 1/nm)"
        )
    hypotheses = np.arange(-span_m, span_m + 0.5 * resolution_m, resolution_m)
    k = a.k_inv_m[mask]
    ya, yb = a.signal[mask], b.signal[mask]
    wa = 1.0 / np.maximum(a.power[mask], 1e-30)
    wb = 1.0 / np.maximum(b.power[mask], 1e-30)
    ta = disc_transfer(k, calibration.radius_m(hypotheses))
    tb = disc_transfer(k, calibration.radius_m(hypotheses + step_m))
    specimen = (wa**2 * ya * ta + wb**2 * yb * tb) / (wa**2 * ta**2 + wb**2 * tb**2 + 1e-300)
    specimen = np.clip(specimen, 0.0, None)
    residual = (wa**2 * (ya - specimen * ta) ** 2 + wb**2 * (yb - specimen * tb) ** 2).sum(axis=1)

    texture_a = texture_b = None
    allowed = np.ones(hypotheses.size, dtype=bool)
    if texture_band_inv_m is not None:
        texture_a = texture_snr(a, texture_band_inv_m)
        texture_b = texture_snr(b, texture_band_inv_m)
        if texture_a < texture_threshold:
            allowed &= np.abs(hypotheses) >= texture_radius_m
        if texture_b < texture_threshold:
            allowed &= np.abs(hypotheses + step_m) >= texture_radius_m
    if not allowed.any():
        raise ValueError("the texture prior excluded every hypothesis: widen the span")
    scored = np.where(allowed, residual, np.inf)
    best = int(np.argmin(scored))
    far = allowed & (
        np.abs(hypotheses - hypotheses[best]) > max(0.5 * abs(step_m), 3.0 * resolution_m)
    )
    margin = (
        float(scored[far].min() / scored[best]) if far.any() and scored[best] > 0 else float("inf")
    )
    h = float(hypotheses[best])
    return PairEstimate(
        offset_m=h,
        step_m=float(step_m),
        radius_a_m=float(calibration.radius_m(h)),
        radius_b_m=float(calibration.radius_m(h + step_m)),
        margin=margin,
        at_edge=best in (0, hypotheses.size - 1),
        texture_a=texture_a,
        texture_b=texture_b,
    )


# -- the sweep --------------------------------------------------------------------------------------


def blur(x: np.ndarray, sigma_px: float) -> np.ndarray:
    """A Gaussian blur by FFT (periodic), which is what the score was measured with."""
    h, w = x.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    return np.fft.ifft2(np.fft.fft2(x) * np.exp(-2 * (np.pi * sigma_px) ** 2 * (fx**2 + fy**2))).real


def sharpness(image: np.ndarray, *, saturated_counts: float = 65000.0) -> float:
    """The 1-4 px band-pass spread over the mean, where the frame is not clipped.

    ``nan`` when under 5 % of the frame is usable. Saturated pixels are left out because a thick Pt cap
    does saturate: up to 45 % of a 120 kx frame.
    """
    a = np.asarray(image, dtype=np.float64)
    band = blur(a, 1.0) - blur(a, 4.0)
    ok = blur((a >= saturated_counts).astype(np.float64), 3.0) < 0.01
    ok[:16], ok[-16:], ok[:, :16], ok[:, -16:] = False, False, False, False
    if ok.sum() < 0.05 * a.size:
        return float("nan")
    return float(band[ok].std() / max(float(a[ok].mean()), 1e-6))


def saturated_fraction(image: np.ndarray, *, saturated_counts: float = 65000.0) -> float:
    return float((np.asarray(image) >= saturated_counts).mean())


@dataclass(frozen=True)
class Peak:
    """The top of a sweep. ``bracketed`` is false when the best sits on an end: not a measurement."""

    at: float
    bracketed: bool
    contrast: float
    best_score: float


def peak_of(positions: list[float] | np.ndarray, scores: list[float] | np.ndarray) -> Peak:
    """A parabola over the top three, kept between its neighbours. ``nan`` scores are left out."""
    xs, ys = np.asarray(positions, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    ok = np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if xs.size == 0:
        return Peak(at=float("nan"), bracketed=False, contrast=1.0, best_score=float("nan"))
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    i = int(np.argmax(ys))
    at = float(xs[i])
    bracketed = 0 < i < xs.size - 1
    if bracketed:
        c2, c1, _ = np.polyfit(xs[i - 1 : i + 2], ys[i - 1 : i + 2], 2)
        if c2 < 0.0:
            at = float(np.clip(-c1 / (2.0 * c2), xs[i - 1], xs[i + 1]))
    low = float(ys.min())
    contrast = float(ys[i] / low) if low > 0.0 else float("inf")
    return Peak(at=at, bracketed=bracketed, contrast=contrast, best_score=float(ys[i]))


__all__ = [
    "PairEstimate",
    "Peak",
    "RingCalibration",
    "RingSpectrum",
    "bessel_j1",
    "blur",
    "disc_transfer",
    "pair_offset",
    "peak_of",
    "ring_spectrum",
    "saturated_fraction",
    "sharpness",
    "texture_snr",
]
