"""Detector chains: counting statistics, the order of filters and noise, and the readout."""

from __future__ import annotations

import math

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene import detectors as det
from autoacem_scene.types import CameraResponse, StemResponse


def lag1(image: np.ndarray, axis: int = 1) -> float:
    """Lag-1 autocorrelation of an image's fluctuations along ``axis``."""
    a = np.asarray(image, dtype=np.float64)
    a = a - a.mean()
    if axis == 1:
        num = (a[:, 1:] * a[:, :-1]).mean()
    else:
        num = (a[1:, :] * a[:-1, :]).mean()
    return float(num / (a * a).mean())


def assert_moments(x: np.ndarray, mean: float, var: float, n_sigma: float = 3.0) -> None:
    """Sample mean and variance within ``n_sigma`` of their sampling error."""
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    m = x.mean()
    s2 = x.var()
    m4 = ((x - m) ** 4).mean()
    assert abs(m - mean) <= n_sigma * math.sqrt(var / n), (m, mean)
    assert abs(s2 - var) <= n_sigma * math.sqrt(max(m4 - s2 * s2, 1e-30) / n), (s2, var)


# --- counting noise ---------------------------------------------------------------------


@pytest.mark.parametrize("lam", [0.01, 0.3, 3.0, 50.0])
def test_poisson_mean_and_variance(lam: float) -> None:
    rng = np.random.default_rng(11)
    x = det.count_noise(np.full((1000, 1000), lam, np.float32), rng)
    assert x.dtype == np.float32 and x.shape == (1000, 1000)
    assert_moments(x, lam, lam)
    assert x.min() >= 0.0


def test_low_lambda_is_exact_poisson() -> None:
    """Below the threshold the counts are integers with an atom at zero of e^-lambda."""
    rng = np.random.default_rng(12)
    lam = 0.3
    x = det.count_noise(np.full((1000, 1000), lam, np.float32), rng)
    assert np.array_equal(x, np.rint(x))
    p0 = float((x == 0).mean())
    assert abs(p0 - math.exp(-lam)) < 4 * math.sqrt(p0 * (1 - p0) / x.size)


def test_mixed_field_switches_per_pixel() -> None:
    """Low and high pixels in one frame each get their own branch and the right moments."""
    rng = np.random.default_rng(13)
    lam = np.zeros((1000, 1000), np.float32)
    lam[:, :500] = 0.3
    lam[:, 500:] = 200.0
    x = det.count_noise(lam, rng)
    assert_moments(x[:, :500], 0.3, 0.3)
    assert_moments(x[:, 500:], 200.0, 200.0)
    assert np.array_equal(x[:, :500], np.rint(x[:, :500]))


@pytest.mark.parametrize("lam", [0.05, 3.0, 50.0])
def test_compound_poisson_variance_is_f_lambda(lam: float) -> None:
    rng = np.random.default_rng(14)
    f = 2.5
    x = det.count_noise(np.full((1000, 1000), lam, np.float32), rng, excess_f=f)
    assert_moments(x, lam, f * lam)


def test_compound_poisson_keeps_the_zero_atom() -> None:
    """A pixel that counts no electron gives no pulse: P(0) = e^-lambda, as for Poisson."""
    rng = np.random.default_rng(15)
    lam = 0.05
    x = det.count_noise(np.full((1000, 1000), lam, np.float32), rng, excess_f=3.0)
    p0 = float((x == 0).mean())
    assert abs(p0 - math.exp(-lam)) < 4 * math.sqrt(p0 * (1 - p0) / x.size)
    assert not np.array_equal(x[x > 0], np.rint(x[x > 0]))  # pulse heights are continuous


def test_count_noise_rejects_bad_input() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        det.count_noise(np.ones((4, 4), np.float32), rng, excess_f=0.5)
    with pytest.raises(ValueError):
        det.count_noise(np.array([[1.0, np.nan]]), rng)
    x = det.count_noise(np.array([[-1e-6, 0.0]], np.float32), rng)
    assert np.array_equal(x, np.zeros((1, 2), np.float32))


# --- fast-axis filter -------------------------------------------------------------------


@pytest.mark.parametrize("a", [0.2, 0.43, 0.6])
def test_fast_axis_filter_lag1_and_mean(a: float) -> None:
    rng = np.random.default_rng(21)
    x = (100.0 + 10.0 * rng.standard_normal((512, 512))).astype(np.float32)
    y = det.fast_axis_filter(x, a, axis=1)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert abs(lag1(y, axis=1) - a) < 0.02
    assert abs(lag1(y, axis=0)) < 0.02
    assert abs(float(y.mean()) - float(x.mean())) < 1e-3 * float(x.mean())
    # Variance of a one-pole on white input: (1 - a) / (1 + a).
    assert abs(float(y.var()) / float(x.var()) - (1 - a) / (1 + a)) < 0.02


def test_fast_axis_filter_matches_the_recursion_on_either_axis() -> None:
    rng = np.random.default_rng(22)
    x = rng.uniform(0.0, 50.0, (64, 900)).astype(np.float32)
    a = 0.43
    ref = np.empty_like(x, dtype=np.float64)
    y = x[:, 0].astype(np.float64)
    for k in range(x.shape[1]):
        y = (1 - a) * x[:, k] + a * y
        ref[:, k] = y
    assert np.allclose(det.fast_axis_filter(x, a, axis=1), ref, rtol=1e-6, atol=1e-5)
    assert np.allclose(det.fast_axis_filter(x.T, a, axis=0), ref.T, rtol=1e-6, atol=1e-5)


def test_fast_axis_filter_keeps_flat_lines_flat_and_zero_is_identity() -> None:
    x = np.full((8, 300), 7.5, np.float32)
    assert np.allclose(det.fast_axis_filter(x, 0.9), 7.5, rtol=1e-6)
    z = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert np.array_equal(det.fast_axis_filter(z, 0.0), z)
    with pytest.raises(ValueError):
        det.fast_axis_filter(z, 1.0)
    with pytest.raises(ValueError):
        det.fast_axis_filter(z, -0.1)


# --- STEM chain -------------------------------------------------------------------------


def _stem(read_noise_e: float = 2.0, fir: float = 0.43, **kw: float) -> StemResponse:
    return StemResponse(
        gain_counts_per_e=10.0, offset_counts=500.0, read_noise_e=read_noise_e, fir_lag1=fir, **kw
    )


def test_read_noise_after_the_filter_reproduces_the_column() -> None:
    """Opaque metal (no signal) records white read noise; vacuum carries the filter's lag-1.

    The column: metal lag-1 0.007, vacuum 0.39-0.43 on the fast axis, 0.017 on the slow one.
    """
    rng = np.random.default_rng(31)
    a, sigma = 0.43, 2.0
    metal, _ = det.stem_counts(np.zeros((512, 512), np.float32), _stem(sigma, a), rng)
    assert abs(lag1(metal, axis=1)) < 0.02
    lam = 200.0
    vacuum, _ = det.stem_counts(np.full((512, 512), lam, np.float32), _stem(sigma, a), rng)
    shot = lam * (1 - a) / (1 + a)  # filtered shot-noise variance per pixel
    expected = a * shot / (shot + sigma**2)
    assert abs(lag1(vacuum, axis=1) - expected) < 0.02
    assert lag1(vacuum, axis=1) > 0.35
    assert abs(lag1(vacuum, axis=0)) < 0.02


def test_probe_blur_acts_on_the_expectation_before_the_noise() -> None:
    """Blurring before counting leaves the noise white across scan lines."""
    rng = np.random.default_rng(32)
    lam = np.full((512, 512), 100.0, np.float32)
    lam[:, 256:] = 300.0
    counts, blurred = det.stem_counts(lam, _stem(0.0, 0.0), rng, probe_sigma_px=1.5)
    assert np.array_equal(blurred, det.gaussian_blur(lam, 1.5))
    assert 100.0 < blurred[0, 255] < 300.0  # the edge is softened
    flat = counts[:, 16:200]
    assert abs(lag1(flat, axis=0)) < 0.02
    assert abs(lag1(flat, axis=1)) < 0.02
    # Noise in electrons follows the dose: variance = lambda (gain 10 counts/e).
    assert abs(float((flat / 10.0).var()) / 100.0 - 1.0) < 0.05


def test_stem_readout_gain_offset_quantisation_and_clipping() -> None:
    rng = np.random.default_rng(33)
    lam = np.zeros((64, 64), np.float32)
    lam[:, 32:] = 1e4
    resp = StemResponse(
        gain_counts_per_e=10.0, offset_counts=500.0, quant_step=4.0, clip_max=40000.0
    )
    counts, _ = det.stem_counts(lam, resp, rng)
    assert counts.dtype == np.float32
    assert np.array_equal(counts % 4.0, np.zeros_like(counts))
    assert np.all(counts[:, :32] == 500.0)  # offset only, no read noise
    assert np.all(counts[:, 32:] == 40000.0)  # saturated at the clip level
    low = StemResponse(offset_counts=-50.0, read_noise_e=1.0)
    c2, _ = det.stem_counts(np.zeros((64, 64), np.float32), low, rng)
    assert c2.min() == 0.0  # clipped at zero, never negative


def test_stem_counts_are_deterministic_for_a_seed() -> None:
    lam = np.random.default_rng(0).uniform(0, 30, (128, 128)).astype(np.float32)
    resp = _stem(1.5, 0.4, excess_f=1.8)
    c1, e1 = det.stem_counts(lam, resp, np.random.default_rng(7), probe_sigma_px=1.2)
    c2, e2 = det.stem_counts(lam, resp, np.random.default_rng(7), probe_sigma_px=1.2)
    c3, _ = det.stem_counts(lam, resp, np.random.default_rng(8), probe_sigma_px=1.2)
    assert np.array_equal(c1, c2) and np.array_equal(e1, e2)
    assert not np.array_equal(c1, c3)


def test_stem_counts_fast_axis_zero_filters_columns() -> None:
    rng = np.random.default_rng(34)
    counts, _ = det.stem_counts(
        np.full((512, 512), 200.0, np.float32), _stem(0.0, 0.43), rng, fast_axis=0
    )
    assert abs(lag1(counts, axis=0) - 0.43) < 0.02
    assert abs(lag1(counts, axis=1)) < 0.02


@pytest.mark.slow
def test_stem_counts_timing_512() -> None:
    """A realistic channel at 512^2: blur, Poisson/Gaussian mix, filter, readout."""
    rng = np.random.default_rng(35)
    lam = rng.uniform(0.0, 40.0, (512, 512)).astype(np.float32)
    resp = _stem(1.2, 0.39, excess_f=1.3)
    det.stem_counts(lam, resp, rng, probe_sigma_px=1.6)
    clock = Clock()
    times = [clock.time(det.stem_counts, lam, resp, rng, probe_sigma_px=1.6) for _ in range(5)]
    ms = 1e3 * float(np.median(times))
    # 16.5 ms at rest with the fixed-consumption noise: the Poisson
    # inverse CDF (~4 ms) and one stream per row for the pulse heights (~4 ms), the
    # Gaussian branch's normals and the read noise (~1-2 ms each); the bound is about twice
    # that
    clock.check(ms, 33.0, "stem_counts 512^2, median of 5")


# --- TEM camera -------------------------------------------------------------------------


def test_camera_psf_after_noise_correlates_the_noise() -> None:
    rng = np.random.default_rng(41)
    lam = np.full((512, 512), 100.0, np.float32)
    resp = CameraResponse(psf_sigma_px=1.0, quant_step=0.0)
    counts, blurred = det.camera_counts(lam, resp, rng)
    assert lag1(counts, axis=1) > 0.2 and lag1(counts, axis=0) > 0.2
    assert np.allclose(blurred, 100.0, rtol=1e-5)
    assert abs(float(counts.mean()) - 100.0) < 0.1


def test_camera_quantisation_binning_and_clip() -> None:
    rng = np.random.default_rng(42)
    lam = np.full((256, 256), 50.0, np.float32)
    lam[:64] = 1e5
    resp = CameraResponse(
        gain_counts_per_e=3.2,
        offset_counts=100.0,
        read_noise_e=2.0,
        psf_sigma_px=2.0,
        quant_step=16.0,
        clip_max=65520.0,
        binning=2,
    )
    counts, blurred = det.camera_counts(lam, resp, rng)
    assert counts.shape == blurred.shape == (128, 128)
    assert np.array_equal(counts % 16.0, np.zeros_like(counts))
    assert counts.max() == 65520.0 and counts.min() >= 0.0
    assert np.allclose(blurred[-10:], 200.0, rtol=1e-5)  # 2 x 2 bins of 50 e
    with pytest.raises(ValueError):
        det.camera_counts(np.ones((5, 4), np.float32), resp, rng)


def test_camera_counts_deterministic() -> None:
    lam = np.full((64, 64), 30.0, np.float32)
    resp = CameraResponse(read_noise_e=1.0, psf_sigma_px=1.5)
    c1, _ = det.camera_counts(lam, resp, np.random.default_rng(5))
    c2, _ = det.camera_counts(lam, resp, np.random.default_rng(5))
    assert np.array_equal(c1, c2)


# --- blur and noise variance ------------------------------------------------------------


def test_gaussian_blur_conserves_and_spreads() -> None:
    img = np.zeros((65, 65), np.float32)
    img[32, 32] = 1.0
    out = det.gaussian_blur(img, 2.0)
    assert out.dtype == np.float32
    assert abs(float(out.sum()) - 1.0) < 1e-5
    _, xx = np.mgrid[:65, :65]
    var_x = float((out * (xx - 32.0) ** 2).sum())
    assert abs(var_x - (4.0 + 1.0 / 12.0)) < 0.02  # pixel-integrated Gaussian
    flat = np.full((20, 30), 3.0, np.float32)
    assert np.allclose(det.gaussian_blur(flat, 5.0), 3.0, rtol=1e-6)  # edges mirror
    assert det.gaussian_blur(flat, 0.01) is flat
    small = np.zeros((3, 3), np.float32)
    small[1, 1] = 9.0
    assert abs(float(det.gaussian_blur(small, 0.3).sum()) - 9.0) < 1e-4


@pytest.mark.parametrize("sigma", [0.3, 1.6, 5.0])
def test_gaussian_blur_conserves_electrons_at_the_edges(sigma: float) -> None:
    """Mirrored edges hand back what a symmetric kernel would push out of the frame."""
    img = np.random.default_rng(6).uniform(0.0, 10.0, (40, 37)).astype(np.float32)
    total = float(img.sum(dtype=np.float64))
    blurred = det.gaussian_blur(img, sigma)
    assert abs(float(blurred.sum(dtype=np.float64)) - total) < 1e-6 * total


def test_noise_variance_e() -> None:
    lam = np.array([[0.0, 1.0], [10.0, 100.0]], np.float32)
    var = det.noise_variance_e(lam, 1.5, 2.0)
    assert var.dtype == np.float32
    assert np.allclose(var, 1.5 * lam + 4.0)


def test_shot_noise_variance_matches_noise_variance_e() -> None:
    """The label variance agrees with what the chain draws (no filter, gain 1)."""
    rng = np.random.default_rng(51)
    lam = np.full((512, 512), 8.0, np.float32)
    resp = StemResponse(
        offset_counts=100.0, read_noise_e=1.5, excess_f=1.6, quant_step=0.0, clip_max=1e9
    )
    counts, blurred = det.stem_counts(lam, resp, rng)
    predicted = float(det.noise_variance_e(blurred, 1.6, 1.5).mean())
    assert_moments(counts - 100.0, 8.0, predicted)


def test_camera_excess_noise_scales_the_variance() -> None:
    """A phosphor's light-yield spread: variance F lambda at the same mean."""
    lam = np.full((256, 256), 50.0, np.float32)
    cam = CameraResponse(read_noise_e=0.0, psf_sigma_px=0.0, quant_step=0.0, clip_max=1e9)
    rng = np.random.default_rng(5)
    one = det.camera_counts(lam, cam, rng)[0]
    two = det.camera_counts(lam, cam, rng, excess_f=2.0)[0]
    assert one.mean() == pytest.approx(50.0, rel=0.01) and two.mean() == pytest.approx(50.0, rel=0.01)
    assert two.var() / one.var() == pytest.approx(2.0, rel=0.05)


def test_camera_excess_factor_comes_from_the_response_unless_overridden() -> None:
    """``CameraResponse.excess_f`` is the camera's own; the keyword only overrides it."""
    lam = np.full((256, 256), 50.0, np.float32)
    cam = CameraResponse(
        read_noise_e=0.0, psf_sigma_px=0.0, quant_step=0.0, clip_max=1e9, excess_f=2.0
    )
    own = det.camera_counts(lam, cam, np.random.default_rng(6))[0]
    same = det.camera_counts(lam, cam, np.random.default_rng(6), excess_f=2.0)[0]
    forced = det.camera_counts(lam, cam, np.random.default_rng(6), excess_f=1.0)[0]
    assert np.array_equal(own, same)
    assert own.var() / forced.var() == pytest.approx(2.0, rel=0.05)


# --- the noise streams: a fixed consumption ----------


def _nudged(lam: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """``lam`` with the differences two platforms' roundings make: a pixel at exactly 0 made
    1e-7, one just below the Gaussian branch moved just above it, and one moved by a
    float32 ulp; and the rows they are in."""
    out = lam.copy()
    out[3, 7] = 1e-7
    out[11, 40] = np.nextafter(np.float32(det.EXACT_POISSON_BELOW), np.float32(np.inf))
    out[29, 5] = np.nextafter(out[29, 5], np.float32(np.inf))
    return out, [3, 11, 29]


def _field() -> np.ndarray:
    """Expected electrons from 0 to 40, with exact zeros (vacuum on HAADF, opaque metal)
    and one pixel just below the Gaussian branch."""
    lam = np.random.default_rng(3).uniform(0.0, 40.0, (48, 64)).astype(np.float32)
    lam[:, :10] = 0.0
    lam[11, 40] = np.nextafter(np.float32(det.EXACT_POISSON_BELOW), np.float32(0.0))
    return lam


@pytest.mark.parametrize("f", [1.0, 1.4])
def test_count_noise_draws_the_same_whatever_lambda(f: float) -> None:
    """The stream advances by the same amount for every lambda of a shape, and a pixel whose
    lambda differs by a rounding moves no other row's draws (rng.poisson drew nothing at
    lambda = 0, one uniform below 10 and more above, so one such pixel moved the whole
    frame's noise and the channels' after it)."""
    lam = _field()
    moved, rows = _nudged(lam)
    a, b = np.random.default_rng(8), np.random.default_rng(8)
    x, y = det.count_noise(lam, a, excess_f=f), det.count_noise(moved, b, excess_f=f)
    assert a.bit_generator.state == b.bit_generator.state
    differ = sorted({int(r) for r in np.flatnonzero((x != y).any(axis=1))})
    assert set(differ) <= set(rows), differ
    # every pixel takes one uniform, whatever its branch
    c = np.random.default_rng(8)
    det.count_noise(np.zeros_like(lam), c, excess_f=f)
    assert c.bit_generator.state == a.bit_generator.state


@pytest.mark.parametrize("mode", ["stem", "camera"])
def test_the_detector_chain_keeps_a_rounding_in_its_rows(mode: str) -> None:
    """Counts, read noise and the channels after: a rounding of one pixel's expectation
    changes the rows it reaches (the fast-axis filter runs along rows; the camera PSF
    reaches its kernel's radius), and every other pixel of the frame and every later frame
    keeps its draws."""
    lam = _field()
    moved, rows = _nudged(lam)
    a, b = np.random.default_rng(9), np.random.default_rng(9)
    if mode == "stem":
        resp = _stem(read_noise_e=1.5, fir=0.4, excess_f=1.3)
        x, y = det.stem_counts(lam, resp, a)[0], det.stem_counts(moved, resp, b)[0]
        reach = set(rows)
    else:
        resp = CameraResponse(read_noise_e=1.5, psf_sigma_px=0.6, excess_f=1.5)
        x, y = det.camera_counts(lam, resp, a)[0], det.camera_counts(moved, resp, b)[0]
        radius = det._gaussian_kernel(0.6).size // 2
        reach = {r + d for r in rows for d in range(-radius, radius + 1)}
    differ = {int(r) for r in np.flatnonzero((x != y).any(axis=1))}
    assert differ <= reach, sorted(differ - reach)
    assert a.bit_generator.state == b.bit_generator.state
    nxt = det.count_noise(lam, a, excess_f=1.3), det.count_noise(lam, b, excess_f=1.3)
    assert np.array_equal(*nxt)


def test_poisson_counts_follow_the_pmf() -> None:
    """The inverse CDF gives Poisson counts: each k's share within 4 sigma of its pmf."""
    lam = 3.7
    x = det.count_noise(np.full((1000, 1000), lam, np.float32), np.random.default_rng(16))
    for k in range(12):
        p = math.exp(-lam) * lam**k / math.factorial(k)
        share = float((x == k).mean())
        assert abs(share - p) < 4.0 * math.sqrt(p * (1.0 - p) / x.size) + 1e-6, (k, share, p)


def test_counts_hold_no_negative_zero() -> None:
    """Rounding a small negative read-noise value gives -0.0, numerically 0 but other bytes
    (and platforms round to either): the readout records +0.0."""
    resp = StemResponse(gain_counts_per_e=1.0, offset_counts=0.0, read_noise_e=0.4, fir_lag1=0.0)
    counts, _ = det.stem_counts(np.zeros((64, 64), np.float32), resp, np.random.default_rng(4))
    assert np.count_nonzero(counts == 0.0) > 1000
    assert not np.signbit(counts).any()
