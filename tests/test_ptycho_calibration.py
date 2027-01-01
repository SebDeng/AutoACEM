"""What a raw scan says about its own calibration, on synthetic fields with known answers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.analysis.ptycho_calibration import (
    angular_pixel_from_disc,
    band_power,
    com_field,
    counting_advised,
    dose_e_per_a2,
    fit_disc,
    fit_rotation,
    pacbed,
    pick_defocus_sign,
)
from autoacem.analysis.ssb import SSBResult


def _disc(radius: float, centre: tuple[float, float], *, edge: float = 1.5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((128, 128), dtype=np.float64)
    r = np.hypot(yy - centre[0], xx - centre[1])
    return 400.0 * np.clip(0.5 - (r - radius) / edge, 0.0, 1.0) + 18.0 + rng.normal(0.0, 3.0, r.shape)


def test_the_disc_reads_its_radius_and_centre_to_a_fraction_of_a_pixel() -> None:
    # The 30 mrad disc at 1.689 mrad/px: 17.76 px, sitting 0.4 px low and 0.3 px left of the axis.
    fit = fit_disc(_disc(17.76, (63.9, 63.2)))
    assert fit.radius_px == pytest.approx(17.76, abs=0.3)
    assert fit.centre_px[0] == pytest.approx(63.9, abs=0.2) and fit.centre_px[1] == pytest.approx(63.2, abs=0.2)
    assert fit.centre_offset_px((128, 128)) == pytest.approx((0.4, -0.3), abs=0.2)
    assert fit.background == pytest.approx(18.0, abs=1.0) and fit.plateau == pytest.approx(418.0, abs=8.0)
    assert angular_pixel_from_disc(fit, 30e-3) == pytest.approx(1.689e-3, rel=0.02)
    # A flat pattern has no disc; so does a pattern that is all disc.
    with pytest.raises(ValueError, match="disc"):
        fit_disc(np.full((16, 16), 3.0))
    with pytest.raises(ValueError, match="positive"):
        angular_pixel_from_disc(fit, 0.0)


def test_pacbed_is_the_mean_pattern_and_the_centre_of_mass_is_per_pattern() -> None:
    rng = np.random.default_rng(1)
    patterns = rng.random((3, 4, 8, 8)).astype(np.float32)
    np.testing.assert_allclose(pacbed(patterns), patterns.mean(axis=(0, 1), dtype=np.float64), rtol=1e-6)
    # A pattern that is one pixel has that pixel's angle as its centre of mass; an empty one reads zero.
    single = np.zeros((1, 2, 8, 8), dtype=np.float32)
    single[0, 0, 5, 2] = 7.0
    com_y, com_x = com_field(single, 2e-3)
    assert com_y[0, 0] == pytest.approx((5 - 3.5) * 2e-3) and com_x[0, 0] == pytest.approx((2 - 3.5) * 2e-3)
    assert com_y[0, 1] == 0.0 and com_x[0, 1] == 0.0
    with pytest.raises(ValueError, match="ny, nx, ky, kx"):
        pacbed(patterns[0])


def _potential_field(seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """The gradient of a lattice of Gaussian bumps, jittered so no symmetry can fake a mirror."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((48, 48), dtype=np.float64)
    phi = np.zeros((48, 48))
    for cy in np.arange(4.0, 48.0, 12.0):
        for cx in np.arange(4.0, 48.0, 9.0):
            sy, sx = cy + rng.normal(0, 0.7), cx + rng.normal(0, 0.7)
            phi += np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 2.0**2))
    fy, fx = np.gradient(phi)
    return fy, fx


def _turned(fy: np.ndarray, fx: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return fx * s + fy * c, fx * c - fy * s


def test_the_rotation_fit_finds_the_turn_and_the_mirror() -> None:
    fy, fx = _potential_field()
    # A camera turned so SSB needs +37 degrees measures the field turned by -37.
    measured_y, measured_x = _turned(fy, fx, -37.0)
    fit = fit_rotation(measured_y, measured_x)
    assert fit.rotation_deg == pytest.approx(37.0, abs=1.5) and not fit.flipped
    assert fit.divergence_skew < 0.0  # atoms are sinks
    assert fit.curl_ratio < 0.2 * fit.other_curl_ratio
    assert len(fit.angles_deg) == len(fit.curl_ratios) == 360
    # The same field off a mirrored camera: only the mirrored fit is curl-free, at the same turn.
    flipped = fit_rotation(-measured_y, measured_x)
    assert flipped.flipped and flipped.rotation_deg == pytest.approx(37.0, abs=1.5)
    # The field as it is needs no turn.
    plain = fit_rotation(fy, fx)
    assert min(plain.rotation_deg, 360.0 - plain.rotation_deg) < 1.5 and not plain.flipped
    with pytest.raises(ValueError, match="flat"):
        fit_rotation(np.zeros((8, 8)), np.zeros((8, 8)))
    with pytest.raises(ValueError, match="step_deg"):
        fit_rotation(fy, fx, step_deg=0.0)


def _result(spectrum: np.ndarray) -> SSBResult:
    return SSBResult(
        object_fourier=spectrum,
        pixel_a=(0.4, 0.4),
        trotter_pixels=np.ones(spectrum.shape, dtype=np.int64),
        bright_field_pixels=100,
        mean_bright_field_counts=1.0,
        cutoff_inv_a=1.0,
    )


def test_the_defocus_sign_is_the_candidate_with_the_band_power() -> None:
    n = 16
    sharp = np.zeros((n, n), dtype=np.complex128)
    sharp[0, 0] = n * n
    qy = np.fft.fftfreq(n, d=0.4)
    qx = np.fft.fftfreq(n, d=0.4)
    band = (np.hypot(qy[:, None], qx[None, :]) > 0.3) & (np.hypot(qy[:, None], qx[None, :]) < 0.9)
    sharp[band] = 3.0
    blurred = sharp.copy()
    blurred[band] = 1.0
    assert band_power(_result(sharp)) == pytest.approx(9.0 * band.sum())
    assert band_power(_result(sharp), low_fraction=0.95) == 0.0
    chosen, powers = pick_defocus_sign({+7e-9: _result(blurred), -7e-9: _result(sharp)})
    assert chosen == -7e-9 and powers[-7e-9] > powers[7e-9]
    with pytest.raises(ValueError, match="fractions"):
        band_power(_result(sharp), low_fraction=0.9, high_fraction=0.5)
    with pytest.raises(ValueError, match="candidates"):
        pick_defocus_sign({})


def test_counting_and_dose_arithmetic() -> None:
    # 1.7 electrons on a 475-pixel disc: count. 5700 on 990: do not.
    assert counting_advised(1.7, 475) and not counting_advised(5700.0, 990)
    assert dose_e_per_a2(5680.0, 0.35) == pytest.approx(5680.0 / 0.1225)
    assert dose_e_per_a2(100.0, (0.5, 0.2)) == pytest.approx(1000.0)
    with pytest.raises(ValueError, match="pixels"):
        counting_advised(1.0, 0)
    with pytest.raises(ValueError, match="positive"):
        dose_e_per_a2(1.0, 0.0)
