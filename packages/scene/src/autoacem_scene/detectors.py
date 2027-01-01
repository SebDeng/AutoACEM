"""From expected electrons to recorded counts, in the order the hardware applies it.

Low dose is the point: the counts come from counting statistics at the view's
dose, never from a clean image with noise added. What a model sees at survey
dose is decided here, so the order of operations matters and is fixed:

STEM (``stem_counts``):
  expected electrons -> probe blur (Gaussian, acts on the EXPECTATION: the probe
  spreads the beam before any electron is counted) -> counting noise (Poisson,
  or compound Poisson with excess factor F > 1: N ~ Poisson(lambda) electrons,
  each with a Gamma-distributed pulse of mean 1 and variance F - 1, so the
  signal given N is Gamma(N / (F - 1), F - 1): mean lambda, variance F lambda)
  -> the amplifier's fast-axis filter on the SIGNAL (one-pole low-pass along
  the scan's fast axis, parametrised by its lag-1 correlation on white input)
  -> white read noise (electrons rms, added AFTER the filter: real
  opaque-metal frames are white, lag-1 0.007, while vacuum frames carry lag-1
  0.39 on the fast axis and 0.017 on the slow axis) -> gain and offset ->
  quantisation -> clipping.

TEM camera (``camera_counts``):
  expected electrons -> counting noise (with the excess factor of the
  phosphor's light yield, ``excess_f``: the FluCam films the fluorescent screen,
  so one electron's pulse varies) -> scintillator PSF (blurs each electron's
  light, so it CORRELATES the noise) -> read noise -> gain and offset ->
  quantisation (the FluCam reads 12 bits x 16) -> clipping.

Poisson draws are exact where lambda < 20 and Gaussian above (measured: the
sparse hybrid is not faster when most pixels are low-lambda, so the switch is
by threshold per pixel, vectorised). How many random numbers a frame draws does
not depend on its expected electrons ("the noise streams" below): every
pixel's count is the inverse CDF of one uniform, and what draws a variable number
(the Gamma pulse heights, the normals) draws from a stream of its own per row, so
a rounding of one pixel's expectation on another platform moves that pixel's
count and at most its row's later draws, never the frame's.

API:

- ``gaussian_blur(image, sigma_px)`` -> float32: separable, truncated at 3-4
  sigma, edge-reflecting; returns the input unchanged for sigma < 0.05 px.
- ``count_noise(lam, rng, excess_f=1.0)`` -> float32 electrons.
- ``fast_axis_filter(signal, lag1, axis=1)`` -> float32: one-pole IIR
  y[k] = (1 - a) x[k] + a y[k-1] along ``axis`` with a chosen so that white
  input gets lag-1 correlation ``lag1``; preserves the mean.
- ``stem_counts(expected_e, response, rng, probe_sigma_px=0.0, fast_axis=1)``
  -> (counts float32, expected_blurred float32).
- ``camera_counts(expected_e, response, rng, *, excess_f=None)`` -> (counts
  float32, expected_blurred float32); ``expected_blurred`` is the expectation
  after the PSF (the noise-free picture of the recording). The excess factor is
  ``response.excess_f``; the keyword, when given, overrides it.
- ``noise_variance_e(expected_blurred, excess_f, read_noise_e)`` -> float32
  per-pixel variance in electrons^2 (F lambda + sigma_e^2), for labels (which also
  take the filters after the counting noise and sigma_e, ``labels.Channel``).
- ``auto_contrast(expected_e, response, setting)`` -> (StemResponse, info): the gain
  and offset an operator's auto brightness/contrast sets from the frame's own expected
  signal (``types.AutoContrast``).
All functions are deterministic for a given ``np.random.Generator`` state.
"""

from __future__ import annotations

import math
from dataclasses import replace
from statistics import NormalDist

import numpy as np

from .types import AutoContrast, CameraResponse, StemResponse

#: Expected electrons per pixel below which counting noise is drawn exactly
#: (Poisson); at and above it a Gaussian of the same mean and variance is used.
#: At lambda = 20 the Poisson skewness is 0.22 and the Gaussian's tail below zero
#: is 4e-6, so the switch is invisible after read noise and quantisation.
EXACT_POISSON_BELOW = 20.0

#: Below this sigma (pixels) a blur moves less than 1e-23 of a pixel's content
#: into its neighbours: the image is returned as is.
_MIN_SIGMA_PX = 0.05

#: The Gaussian kernel is truncated at 4 sigma, where the two tails hold 6e-5.
_TRUNCATE_SIGMA = 4.0

#: Below this pole the previous sample's weight is under float32 resolution.
_MIN_POLE = 1e-7

#: The block IIR scales samples by a^-t; blocks stop before a^-t reaches 1e150,
#: which leaves float64 headroom for any signal below 1e150 electrons.
_IIR_DECADES = 150.0


def _as_image(image: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(image, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {a.shape}")
    return a


def _gaussian_kernel(sigma_px: float) -> np.ndarray:
    """The pixel-integrated Gaussian: tap t is the Gaussian's mass on [t - 1/2, t + 1/2].

    Integrating over the pixel instead of sampling at its centre keeps a blur
    narrower than a pixel from vanishing (the same rule as the rasteriser's: no
    point sampling) and tends to the identity as sigma -> 0. For sigma >~ 0.5 px
    its variance is sigma^2 + 1/12 px^2, i.e. sigma + 1.6% at 1.6 px.
    """
    radius = max(1, math.ceil(_TRUNCATE_SIGMA * sigma_px + 0.5))
    edges = (np.arange(-radius, radius + 2, dtype=np.float64) - 0.5) / (math.sqrt(2.0) * sigma_px)
    cdf = 0.5 * (1.0 + np.array([math.erf(e) for e in edges]))
    taps = np.diff(cdf)
    return taps / taps.sum()


def _blur_axis(x: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Convolve float32 ``x`` with a symmetric odd ``kernel`` along ``axis``, mirror edges."""
    r = kernel.size // 2
    n = x.shape[axis]
    pad = [(0, 0)] * x.ndim
    pad[axis] = (r, r)
    # 'symmetric' mirrors about the outer pixel edge (d c b a | a b c d): the
    # half-sample reflection that keeps a flat region flat right up to the edge.
    xp = np.pad(x, pad, mode="symmetric")

    def window(start: int) -> np.ndarray:
        index = [slice(None)] * x.ndim
        index[axis] = slice(start, start + n)
        return xp[tuple(index)]

    out = window(r) * np.float32(kernel[r])
    tmp = np.empty_like(out)
    for t in range(1, r + 1):
        np.add(window(r - t), window(r + t), out=tmp)
        tmp *= np.float32(kernel[r + t])
        out += tmp
    return out


def gaussian_blur(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """Blur a 2-D image by an isotropic Gaussian of ``sigma_px`` pixels (separable).

    The kernel is the pixel-integrated Gaussian truncated at 4 sigma and
    normalised to unit sum. Edges mirror about the outer pixel edge, which with
    a symmetric kernel returns to the image exactly what would have left it: the
    total (the electrons) is conserved, and a flat image stays flat. Below
    0.05 px the input is returned as float32 without copying.
    """
    a = _as_image(image, "image")
    sigma = float(sigma_px)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"sigma_px must be finite and >= 0, got {sigma_px!r}")
    if sigma < _MIN_SIGMA_PX:
        return a
    kernel = _gaussian_kernel(sigma)
    return _blur_axis(_blur_axis(a, kernel, 1), kernel, 0)


# --- the noise streams ------------------------------------
#
# How many random numbers a frame's noise draws must not depend on its expected electrons:
# then a pixel whose expectation differs by a rounding between two platforms changes its
# own draw and nothing else. ``rng.poisson`` drew nothing at lambda = 0, one uniform below
# 10 and a variable number above (rejection), and the Gaussian branch and the read noise
# followed from the same stream, so a pixel at exactly 0 on one platform and 1e-16 on
# another moved every later draw: the whole noise of the frame and of the channels after it
# (4 of 264 emulated views; 93 % of a frame's pixels in the Mac-Linux comparison). Now:
#
# - every pixel takes one uniform from the parent stream, and below EXACT_POISSON_BELOW
#   its count is the Poisson inverse CDF there (``_poisson_quantile``);
# - the rest comes from streams of one row each (``_RowStreams``, made from a fixed number
#   of the parent's draws): a row holding a Gaussian-branch pixel draws one normal per
#   column, and the pixel takes its column's; a row's Gamma pulse heights are drawn in
#   column order; each row draws its read noise. A Gamma's draws depend on its pixels'
#   counts, and a ziggurat's rare rejections on a libm exp: whatever such a difference
#   moves stays in its row and stage.


#: The live pixels of the Poisson inversion are packed when fewer than this share of them
#: are still searching (each pass then works on the survivors only); packing on every pass
#: was 2.4x slower at lambda in [0, 20).
_POISSON_PACK_SHARE = 0.1


def _poisson_quantile(u: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Poisson counts (float32) at uniforms ``u`` for means ``lam`` (float64, >= 0): the
    number of CDF terms <= u, each term from the last by p_k = p_(k-1) lam / k (no libm
    call after the first, exp(-lam)). A count moves between platforms only where its
    uniform lies within a rounding of a CDF term."""
    out = np.zeros(u.shape, dtype=np.float32)
    p = np.exp(-lam)
    live = np.flatnonzero(u >= p)
    if live.size == 0:
        return out
    uu, ll, pp = u[live], lam[live], p[live]
    cdf = pp.copy()
    k = np.ones(live.size, dtype=np.float32)
    top = float(ll.max())
    # the CDF's rounding can stop it short of a uniform within ~1e-15 of 1: cap the search
    kmax = int(top + 12.0 * math.sqrt(top) + 12.0)
    more = np.empty(live.size, dtype=bool)
    for j in range(1, kmax + 1):
        pp *= ll
        pp /= j
        cdf += pp
        np.greater_equal(uu, cdf, out=more)
        n_more = int(np.count_nonzero(more))
        if n_more == 0:
            break
        k += more
        if n_more < _POISSON_PACK_SHARE * live.size:
            done = ~more
            out[live[done]] = k[done]
            live, uu, ll, pp, cdf, k = (a[more] for a in (live, uu, ll, pp, cdf, k))
            more = np.empty(live.size, dtype=bool)
    out[live] = k
    return out


class _RowStreams:
    """One random stream per row of a frame, all made from two raw draws of the parent (a
    fixed consumption): what a row draws, however much, moves no other row's draws and
    not the parent's. Row r's stream is a PCG64 seeded from those draws and advanced by
    r 2^64 steps, so no two rows' streams overlap."""

    _STRIDE = 1 << 64

    def __init__(self, rng: np.random.Generator) -> None:
        raw = rng.bit_generator.random_raw(2)
        self._bits = np.random.PCG64(np.random.SeedSequence([int(v) for v in raw]))
        self._start = self._bits.state
        self._gen = np.random.Generator(self._bits)

    def row(self, r: int) -> np.random.Generator:
        """Row ``r``'s stream, from its start."""
        self._bits.state = self._start
        if r:
            self._bits.advance(int(r) * self._STRIDE)
        return self._gen


def _row_length(shape: tuple[int, ...]) -> int:
    """Pixels per row of a frame of ``shape``: its last axis (a scalar is one row)."""
    return int(shape[-1]) if len(shape) and shape[-1] else 1


def _row_runs(idx: np.ndarray, width: int) -> list[tuple[int, int, int]]:
    """(row, start, stop) of the runs of flat indices ``idx`` (ascending) in each row."""
    if idx.size == 0:
        return []
    row = idx // width
    starts = np.flatnonzero(np.diff(row, prepend=-1))
    stops = np.append(starts[1:], row.size)
    return list(zip(row[starts].tolist(), starts.tolist(), stops.tolist(), strict=True))


def count_noise(lam: np.ndarray, rng: np.random.Generator, excess_f: float = 1.0) -> np.ndarray:
    """Draw detected electrons (or their pulse-height sum) for expected electrons ``lam``.

    ``excess_f`` = 1 is an ideal counter: exact Poisson where lambda < 20,
    Gaussian(lambda, lambda) above. ``excess_f`` = F > 1 is a scintillator/PMT:
    each counted electron gives a pulse of mean 1 and variance F - 1 (Gamma), so
    where lambda < 20 the result is N ~ Poisson(lambda) followed by
    Gamma(N / (F - 1), F - 1) (exactly 0 when N = 0: at survey HAADF doses most
    pixels see no electron at all), and Gaussian(lambda, F lambda) above. Either
    way the mean is lambda and the variance F lambda. Negative expectations
    (rounding in the caller) count as zero.

    ``rng`` gives one uniform per pixel (a Poisson count is its inverse CDF there) and
    four raw draws, whatever lambda is; the normals of the Gaussian branch and the Gamma
    pulse heights come from streams of one row each (rows along the last axis): "the
    noise streams" above.
    """
    f = float(excess_f)
    if not (math.isfinite(f) and f >= 1.0):
        raise ValueError(f"excess_f must be finite and >= 1, got {excess_f!r}")
    lam_a = np.asarray(lam, dtype=np.float32)
    if not np.isfinite(lam_a).all():
        raise ValueError("expected electrons must be finite")
    flat = np.maximum(lam_a.ravel(), np.float32(0.0))
    width = _row_length(lam_a.shape)
    u = rng.random(flat.size)  # one per pixel, whatever its lambda
    normals, pulses = _RowStreams(rng), _RowStreams(rng)
    out = np.empty(flat.shape, dtype=np.float32)
    low = flat < EXACT_POISSON_BELOW
    n_low = int(np.count_nonzero(low))
    if n_low == flat.size:
        idx_low, idx_high = None, np.zeros(0, dtype=np.intp)
    elif n_low == 0:
        idx_low, idx_high = np.zeros(0, dtype=np.intp), None
    else:
        idx_low, idx_high = np.flatnonzero(low), np.flatnonzero(~low)

    # Exact branch: Poisson counts, then the pulse-height sum for F > 1.
    if idx_low is None or idx_low.size:
        lam_low = flat if idx_low is None else flat[idx_low]
        n = _poisson_quantile(u if idx_low is None else u[idx_low], lam_low.astype(np.float64))
        if f > 1.0:
            hit = np.flatnonzero(n)
            at = hit if idx_low is None else idx_low[hit]
            for r, a, b in _row_runs(at, width):
                k = hit[a:b]
                n[k] = pulses.row(r).gamma(n[k] / (f - 1.0), f - 1.0).astype(np.float32)
        if idx_low is None:
            out[:] = n
        else:
            out[idx_low] = n

    # Gaussian branch (lambda >= 20): mean lambda, variance F lambda, never negative.
    if idx_high is None or idx_high.size:
        if idx_high is None:  # every pixel: each row's normals, in order
            z = np.empty((flat.size // width, width), dtype=np.float32)
            for r in range(z.shape[0]):
                z[r] = normals.row(r).standard_normal(width, dtype=np.float32)
            z = z.ravel()
        else:
            z = np.empty(idx_high.size, dtype=np.float32)
            for r, a, b in _row_runs(idx_high, width):
                row = normals.row(r).standard_normal(width, dtype=np.float32)
                z[a:b] = row[idx_high[a:b] % width]
        lam_high = flat if idx_high is None else flat[idx_high]
        g = lam_high + np.sqrt(np.float32(f) * lam_high) * z
        np.maximum(g, np.float32(0.0), out=g)
        if idx_high is None:
            out[:] = g
        else:
            out[idx_high] = g
    return out.reshape(lam_a.shape)


def fast_axis_filter(signal: np.ndarray, lag1: float, axis: int = 1) -> np.ndarray:
    """One-pole low-pass along the scan's fast axis: y[k] = (1 - a) x[k] + a y[k-1].

    For white input the lag-1 correlation of y is a, so a = ``lag1`` (0 <= lag1 < 1;
    0 returns the input). The DC gain is 1, so a flat line stays exactly flat
    and the mean is kept up to the lag of a / (1 - a) pixels at a line's end.
    Each line starts at steady state on its first sample (y[-1] = x[0]): the
    beam waits on the line's first pixel during flyback, so the amplifier has
    settled there.

    Computed in closed form per block of samples, y[s + t] = a^(t+1) y[s-1] +
    (1 - a) a^t cumsum_u(a^-u x[s+u]), in float64: a handful of array passes,
    whatever the pole (0.7 ms at 512^2, 3 ms at 1024^2).
    """
    a = float(lag1)
    if not (math.isfinite(a) and 0.0 <= a < 1.0):
        raise ValueError(f"lag1 must be in [0, 1), got {lag1!r}")
    x = np.asarray(signal, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"signal must be a 2-D array, got shape {x.shape}")
    if axis not in (0, 1, -1, -2):
        raise ValueError(f"axis must be 0 or 1, got {axis!r}")
    axis %= 2
    n = x.shape[axis]
    if a < _MIN_POLE or n < 2:
        return x

    block = max(2, min(n, int(_IIR_DECADES / -math.log10(a))))
    t = np.arange(block, dtype=np.float64)
    inv_p = a ** (-t)
    gain_x = (1.0 - a) * a**t
    gain_prev = a ** (t + 1.0)
    shape = (block, 1) if axis == 0 else (1, block)
    inv_p, gain_x, gain_prev = (v.reshape(shape) for v in (inv_p, gain_x, gain_prev))

    def take(start: int, stop: int) -> tuple[slice, ...]:
        return (slice(start, stop), slice(None)) if axis == 0 else (slice(None), slice(start, stop))

    out = np.empty(x.shape, dtype=np.float32)
    first = take(0, 1)
    y_prev = x[first].astype(np.float64)
    for s in range(0, n, block):
        m = min(block, n - s)
        sl = take(s, s + m)
        part = take(0, m)
        blk = x[sl].astype(np.float64)
        blk *= inv_p[part]
        np.cumsum(blk, axis=axis, out=blk)
        blk *= gain_x[part]
        blk += y_prev * gain_prev[part]
        out[sl] = blk
        last = take(m - 1, m)
        y_prev = blk[last].copy()
    return out


def _quantise_clip(counts: np.ndarray, quant_step: float, clip_max: float) -> np.ndarray:
    """Round to the nearest multiple of ``quant_step`` (0 = no quantisation), clip, in place.

    Rounding (not flooring) keeps the ADC unbiased; clipping comes after, so a
    clip level that is a multiple of the step is reached exactly.
    """
    q = float(quant_step)
    if not (math.isfinite(q) and q >= 0.0):
        raise ValueError(f"quant_step must be finite and >= 0, got {quant_step!r}")
    if not float(clip_max) > 0.0:
        raise ValueError(f"clip_max must be > 0, got {clip_max!r}")
    if q > 0.0:
        if q == 1.0:
            np.rint(counts, out=counts)
        else:
            counts /= np.float32(q)
            np.rint(counts, out=counts)
            counts *= np.float32(q)
    np.clip(counts, np.float32(0.0), np.float32(clip_max), out=counts)
    # -0.0 (a rounding of a small negative value) becomes +0.0: numerically the same, but
    # a digest of the bytes tells them apart, and platforms round to either
    counts += np.float32(0.0)
    return counts


def _readout(
    signal_e: np.ndarray,
    read_noise_e: float,
    gain: float,
    offset: float,
    quant_step: float,
    clip_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """White read noise (electrons), gain, offset, quantisation and clipping, in that order."""
    sigma = float(read_noise_e)
    if not (math.isfinite(sigma) and sigma >= 0.0):
        raise ValueError(f"read_noise_e must be finite and >= 0, got {read_noise_e!r}")
    out = np.array(signal_e, dtype=np.float32, copy=True)
    rows = _RowStreams(rng)  # made whether or not sigma > 0: a fixed consumption
    if sigma > 0.0:
        # each row's from its own stream: a rejection in the ziggurat that a platform's
        # libm decides otherwise moves that row's draws only
        z = np.empty(out.shape, dtype=np.float32)
        lines = z.reshape(-1, _row_length(out.shape))
        for r in range(lines.shape[0]):
            lines[r] = rows.row(r).standard_normal(lines.shape[1], dtype=np.float32)
        z *= np.float32(sigma)
        out += z
    out *= np.float32(gain)
    out += np.float32(offset)
    return _quantise_clip(out, quant_step, clip_max)


def stem_counts(
    expected_e: np.ndarray,
    response: StemResponse,
    rng: np.random.Generator,
    probe_sigma_px: float = 0.0,
    fast_axis: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Recorded counts of one STEM detector channel, and the blurred expectation.

    ``expected_e`` are the expected DETECTED electrons per pixel (``imaging``
    has already applied ``response.efficiency``; it is not applied again here).
    Order: probe blur of the expectation -> counting noise (``excess_f``) ->
    fast-axis filter (``fir_lag1``, along ``fast_axis``) -> white read noise ->
    gain and offset -> quantisation -> clipping. Returns ``(counts,
    expected_blurred)``, the latter in electrons, for visibility labels.
    """
    expected = _as_image(expected_e, "expected_e")
    blurred = gaussian_blur(expected, probe_sigma_px)
    signal = count_noise(blurred, rng, response.excess_f)
    signal = fast_axis_filter(signal, response.fir_lag1, axis=fast_axis)
    counts = _readout(
        signal,
        response.read_noise_e,
        response.gain_counts_per_e,
        response.offset_counts,
        response.quant_step,
        response.clip_max,
        rng,
    )
    return counts, blurred


def _bin(expected: np.ndarray, k: int) -> np.ndarray:
    ny, nx = expected.shape
    if ny % k or nx % k:
        raise ValueError(f"a {ny} x {nx} expectation cannot be binned {k} x {k}")
    return (
        expected.reshape(ny // k, k, nx // k, k)
        .sum(axis=(1, 3), dtype=np.float64)
        .astype(np.float32)
    )


def camera_counts(
    expected_e: np.ndarray,
    response: CameraResponse,
    rng: np.random.Generator,
    *,
    excess_f: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recorded counts of a TEM camera frame, and the expectation after the PSF.

    Order: k x k binning of the expectation (``response.binning``; exact for the
    counting noise, since a sum of Poisson variables is Poisson) -> counting
    noise with excess factor ``excess_f`` (the spread of one electron's light
    yield; 1 = Poisson; ``response.excess_f`` unless the keyword is given) -> scintillator PSF on the noisy signal (it correlates
    the noise) -> white read noise (once per output pixel: on-chip binning) ->
    gain and offset -> quantisation -> clipping.

    ``expected_e`` is on the sensor's unbinned pixel grid and the output is
    ``binning`` times smaller each way. ``psf_sigma_px`` is in sensor pixels (a
    property of the scintillator), so on the binned grid it acts as
    ``psf_sigma_px / binning``.
    """
    expected = _as_image(expected_e, "expected_e")
    k = int(response.binning)
    if k < 1 or k != response.binning:
        raise ValueError(f"binning must be a positive integer, got {response.binning!r}")
    if k > 1:
        expected = _bin(expected, k)
    sigma = float(response.psf_sigma_px) / k
    f = response.excess_f if excess_f is None else excess_f
    signal = gaussian_blur(count_noise(expected, rng, f), sigma)
    counts = _readout(
        signal,
        response.read_noise_e,
        response.gain_counts_per_e,
        response.offset_counts,
        response.quant_step,
        response.clip_max,
        rng,
    )
    return counts, gaussian_blur(expected, sigma)


def noise_variance_e(
    expected_blurred: np.ndarray, excess_f: float, read_noise_e: float
) -> np.ndarray:
    """Per-pixel noise variance in electrons^2: F lambda + sigma_e^2.

    ``expected_blurred`` is the expectation the noise is drawn from: after the
    blurs that act BEFORE the counting (the STEM probe), before the filters that
    act after it (the fast-axis filter, the camera PSF). Those filters act on the
    counting noise and the signal alike, but NOT on the read and quantisation noise
    (sigma_e, added after them), so they are not invertible on the recording: the
    information they cost is the labels' business (``labels``, "Filters after the
    noise", from the filters and sigma_e^2 given in ``labels.Channel``), and this per-pixel
    variance is the one before them.
    """
    lam = np.maximum(np.asarray(expected_blurred, dtype=np.float32), np.float32(0.0))
    var = lam * np.float32(excess_f)
    r = float(read_noise_e)
    var += np.float32(r * r)  # a product: x ** 2 is libm's pow (_detmath)
    return var


# --- an operator's brightness and contrast -----------------------

#: At most this many pixels of a frame are read for its auto contrast (an even subsample).
AUTO_CONTRAST_SAMPLES = 65536


def auto_contrast(
    expected_e: np.ndarray, response: StemResponse, setting: AutoContrast
) -> tuple[StemResponse, dict[str, float | bool]]:
    """The response with the gain and offset an operator's auto brightness/contrast sets
    for this frame (``types.AutoContrast``), and what it read: ``e_dark`` and ``e_bright``
    (the frame's ends in detected electrons) and ``gain_limited`` (the gain hit its range).

    The ends are the setting's percentiles of the expected electrons (an even subsample of
    at most ``AUTO_CONTRAST_SAMPLES`` pixels) widened by the counting and read noise at
    those percentiles' normal quantiles (z sqrt(F lambda + sigma^2)): an auto contrast
    reads the noisy frame, whose ends at a few electrons a pixel are its noise.

    counts = offset + gain x electrons, with the bright end at ``dark + level x (clip_max -
    dark)`` and the dark end at ``dark``: the dark level is ``dark_fraction x clip_max``
    (the offset then follows, and may be negative: brightness lowered below the detector's
    dark level), or the response's own offset at zero electrons.

    The dark end is not clamped at zero electrons: over vacuum (no expected signal) it is the
    read noise's lower quantile, ``-z sigma``, so the brightness keeps the noise floor above
    zero counts and the vacuum's noise is recorded whole, not half-wave rectified (``e_dark``
    may then be negative). With the brightness left at the detector's offset, that offset is
    raised as far as the noise floor needs -- the dark level becomes ``max(offset, gain x
    (-e_dark))``, solved together with the gain -- as an operator raises the brightness of a
    frame whose noise reads below zero (clamping the dark end at
    zero put 1-44 % of the pixels of a third of the generic HAADF and ADF frames at 0 counts).
    """
    e = np.asarray(expected_e, dtype=np.float32)
    step = max(1, math.ceil(math.sqrt(e.size / AUTO_CONTRAST_SAMPLES)))
    sub = e[::step, ::step] if e.ndim == 2 else e.ravel()[::step]
    p_lo, p_hi = (float(q) for q in setting.percentiles)
    if not 0.0 <= p_lo <= p_hi <= 100.0:
        raise ValueError(f"percentiles need 0 <= lo <= hi <= 100, got {setting.percentiles}")
    q_lo, q_hi = (float(v) for v in np.percentile(sub, [p_lo, p_hi]))
    q_lo, q_hi = max(q_lo, 0.0), max(q_hi, 0.0)
    unit = NormalDist()

    def noise(lam: float) -> float:
        r = float(response.read_noise_e)
        return math.sqrt(float(response.excess_f) * lam + r * r)

    z_hi = unit.inv_cdf(min(max(p_hi, 50.0), 99.99) / 100.0)
    z_lo = unit.inv_cdf(min(max(100.0 - p_lo, 50.0), 99.99) / 100.0)
    e_hi = q_hi + z_hi * noise(q_hi)
    e_lo = q_lo - z_lo * noise(q_lo)  # below zero over vacuum: the read noise's lower tail
    clip = float(response.clip_max)
    level = float(setting.level)
    g_lo, g_hi = (float(v) for v in setting.gain_range)

    def gain_for(dark: float, span: float) -> float:
        return level * max(clip - dark, 0.0) / span

    if setting.dark_fraction is None:
        # zero electrons stay at the detector's dark level, raised only when the gain would
        # put the noise floor below zero counts: dark = max(offset, gain x floor), where the
        # gain itself falls as the dark level rises (gain = level (clip - dark) / span), so
        # the raised level is the fixed point dark = floor level clip / (span + floor level)
        span = max(e_hi, float(setting.min_span_e))
        floor = max(-e_lo, 0.0)
        dark = float(response.offset_counts)
        want = gain_for(dark, span)
        if floor * min(max(want, g_lo), g_hi) > dark:
            want = gain_for(floor * level * clip / (span + floor * level), span)
            dark = max(dark, floor * min(max(want, g_lo), g_hi))
        e_dark = 0.0
    else:
        dark, e_dark = float(setting.dark_fraction) * clip, e_lo
        span = max(e_hi - e_dark, float(setting.min_span_e))
        want = gain_for(dark, span)
    gain = min(max(want, g_lo), g_hi)
    offset = dark - gain * e_dark
    info = {"e_dark": e_lo, "e_bright": e_hi, "gain_limited": bool(gain != want)}
    return replace(response, gain_counts_per_e=gain, offset_counts=offset), info


__all__ = [
    "AUTO_CONTRAST_SAMPLES",
    "EXACT_POISSON_BELOW",
    "auto_contrast",
    "camera_counts",
    "count_noise",
    "fast_axis_filter",
    "gaussian_blur",
    "noise_variance_e",
    "stem_counts",
]
