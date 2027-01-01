"""Aberration-physics tests: chi convention, probe PSF geometry, wavelength.

The PSF tests run in the genuinely physical regime — 200 kV wavelength on
near-atomic (20 pm) pixels — where the FFT frequency grid resolves the 30
mrad aperture, and check the geometric-optics predictions: pure-C1 blur
sigma ~= alpha/2*|C1| per axis, A1 elongation along arg(A1)/2, B2 comet
asymmetry, and the exact C1*tau beam-tilt displacement. Odd grid sizes keep
the frequency grid symmetric so symmetry assertions are exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics import CONTROL_NAMES, Aberrations, chi, probe_psf, wavelength_m

_ALPHA_RAD = 30e-3
_LAMBDA_M = wavelength_m(200e3)
_PX_M = 0.02e-9
_SIZE = 255


def _psf(ab: Aberrations, tilt: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    return probe_psf(
        ab,
        wavelength_m=_LAMBDA_M,
        aperture_rad=_ALPHA_RAD,
        pixel_size_m=_PX_M,
        size_px=_SIZE,
        tilt_rad=tilt,
    )


def _moments(psf: np.ndarray) -> tuple[float, float, float, float, float]:
    """(centroid_x, centroid_y, var_x, var_y, cov_xy) in pixel units."""
    n = psf.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    cx = float((psf * x).sum())
    cy = float((psf * y).sum())
    vx = float((psf * (x - cx) ** 2).sum())
    vy = float((psf * (y - cy) ** 2).sum())
    vxy = float((psf * (x - cx) * (y - cy)).sum())
    return cx, cy, vx, vy, vxy


def test_wavelength_200kv() -> None:
    assert wavelength_m(200e3) == pytest.approx(2.508e-12, rel=1e-3)


def test_wavelength_rejects_nonpositive_voltage() -> None:
    with pytest.raises(ValueError):
        wavelength_m(0.0)


def test_chi_pure_c1_matches_stated_formula() -> None:
    # chi = (2*pi/lambda) * (1/2) * C1 * |omega|^2 for pure defocus.
    ab = Aberrations(c1_m=1e-6)
    theta = 20e-3
    expected = (2.0 * np.pi / _LAMBDA_M) * 0.5 * 1e-6 * theta**2
    assert float(chi(theta, 0.0, ab, _LAMBDA_M)) == pytest.approx(expected)
    assert float(chi(0.0, theta, ab, _LAMBDA_M)) == pytest.approx(expected)


def test_chi_a1_two_fold_azimuth() -> None:
    # chi(A1 only) = (2*pi/lambda) * |A1|/2 * theta^2 * cos(2*phi - arg A1):
    # opposite signs along x and y for real A1, zero at 45 degrees.
    ab = Aberrations(a1_m=1e-7 + 0j)
    theta = 20e-3
    along_x = float(chi(theta, 0.0, ab, _LAMBDA_M))
    along_y = float(chi(0.0, theta, ab, _LAMBDA_M))
    diag = float(chi(theta / np.sqrt(2.0), theta / np.sqrt(2.0), ab, _LAMBDA_M))
    expected = (2.0 * np.pi / _LAMBDA_M) * 0.5 * 1e-7 * theta**2
    assert along_x == pytest.approx(expected)
    assert along_y == pytest.approx(-expected)
    assert diag == pytest.approx(0.0, abs=1e-9)


def test_psf_is_normalized_nonnegative_and_centered() -> None:
    psf = _psf(Aberrations())
    assert psf.shape == (_SIZE, _SIZE)
    assert float(psf.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(psf.min()) >= 0.0
    peak = np.unravel_index(int(np.argmax(psf)), psf.shape)
    assert peak == (_SIZE // 2, _SIZE // 2)


def test_pure_c1_width_grows_linearly_and_matches_alpha_scale() -> None:
    widths = {}
    for c1 in (20e-9, 40e-9):
        _, _, vx, vy, _ = _moments(_psf(Aberrations(c1_m=c1)))
        assert np.sqrt(vx) == pytest.approx(np.sqrt(vy), rel=0.02)  # isotropic
        widths[c1] = np.sqrt(vx)
        # geometric blur disk of radius alpha*|C1|: per-axis sigma = alpha*|C1|/2
        predicted = _ALPHA_RAD * c1 / 2.0 / _PX_M
        assert 0.6 * predicted < widths[c1] < 1.6 * predicted
    assert widths[40e-9] / widths[20e-9] == pytest.approx(2.0, rel=0.15)


def test_a1_elongation_axis_matches_encoded_azimuth() -> None:
    # Elongation azimuth is arg(A1)/2 (with C1 background making it visible).
    # arg(A1) = 0 -> principal axis along x (0 degrees).
    _, _, vx, vy, vxy = _moments(_psf(Aberrations(c1_m=30e-9, a1_m=15e-9 + 0j)))
    assert vx > 1.5 * vy
    axis_deg = 0.5 * np.degrees(np.arctan2(2.0 * vxy, vx - vy))
    assert abs(axis_deg) < 5.0
    # arg(A1) = 90 degrees -> principal axis at 45 degrees.
    _, _, vx, vy, vxy = _moments(_psf(Aberrations(c1_m=30e-9, a1_m=15e-9j)))
    axis_deg = 0.5 * np.degrees(np.arctan2(2.0 * vxy, vx - vy))
    assert axis_deg == pytest.approx(45.0, abs=5.0)


def test_b2_third_moment_along_coma_azimuth() -> None:
    psf = _psf(Aberrations(b2_m=600e-9 + 0j))
    cx, cy, vx, vy, _ = _moments(psf)
    n = psf.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    skew_x = float((psf * (x - cx) ** 3).sum()) / vx**1.5
    skew_y = float((psf * (y - cy) ** 3).sum()) / vy**1.5
    assert abs(skew_x) > 0.2  # comet asymmetry along the coma azimuth (arg B2 = 0)
    assert abs(skew_y) < 0.02  # symmetric perpendicular to it
    # rotating B2 by 90 degrees rotates the comet onto y
    psf = _psf(Aberrations(b2_m=600e-9j))
    cx, cy, vx, vy, _ = _moments(psf)
    skew_x = float((psf * (x - cx) ** 3).sum()) / vx**1.5
    skew_y = float((psf * (y - cy) ** 3).sum()) / vy**1.5
    assert abs(skew_y) > 0.2
    assert abs(skew_x) < 0.02


def test_beam_tilt_displaces_pure_c1_psf_by_c1_tau() -> None:
    c1 = 30e-9
    tau = 3e-3
    cx, cy, _, _, _ = _moments(_psf(Aberrations(c1_m=c1), tilt=(tau, 0.0)))
    predicted_px = c1 * tau / _PX_M  # ~4.5 px
    assert (cx - _SIZE // 2) == pytest.approx(predicted_px, rel=0.3)
    assert abs(cy - _SIZE // 2) < 0.5
    # and along y for a y tilt
    cx, cy, _, _, _ = _moments(_psf(Aberrations(c1_m=c1), tilt=(0.0, tau)))
    assert (cy - _SIZE // 2) == pytest.approx(predicted_px, rel=0.3)
    assert abs(cx - _SIZE // 2) < 0.5


def test_psf_rejects_unresolvable_aperture() -> None:
    # nm-scale pixels cannot resolve a 30 mrad aperture at the physical
    # wavelength — the caller must inflate the sampling wavelength instead.
    with pytest.raises(ValueError):
        probe_psf(
            Aberrations(),
            wavelength_m=_LAMBDA_M,
            aperture_rad=_ALPHA_RAD,
            pixel_size_m=1e-9,
            size_px=129,
        )


def test_controls_round_trip_and_validation() -> None:
    ab = Aberrations(
        c1_m=1e-6, a1_m=150e-9 - 100e-9j, b2_m=2e-6 + 3e-6j, a2_m=-4e-6 + 5e-6j
    )
    controls = ab.to_controls()
    assert set(controls) == set(CONTROL_NAMES)
    assert controls["C1"] == pytest.approx(1e-6)
    assert controls["A1.x"] == pytest.approx(150e-9)
    assert controls["A1.y"] == pytest.approx(-100e-9)
    assert Aberrations.from_controls(controls) == ab
    # missing names default to zero; unknown names refuse
    assert Aberrations.from_controls({"A1.x": 1e-9}) == Aberrations(a1_m=1e-9 + 0j)
    with pytest.raises(ValueError):
        Aberrations.from_controls({"C3": 1e-3})


def test_chi_round_residuals_c3_and_c5() -> None:
    theta = 20e-3
    ab = Aberrations(c3_m=1e-3, c5_m=2.0)
    expected = (2.0 * np.pi / _LAMBDA_M) * (0.25 * 1e-3 * theta**4 + (1.0 / 6.0) * 2.0 * theta**6)
    assert float(chi(theta, 0.0, ab, _LAMBDA_M)) == pytest.approx(expected)
    assert float(chi(0.0, theta, ab, _LAMBDA_M)) == pytest.approx(expected)
    assert Aberrations().c3_m == 0.0 and Aberrations().c5_m == 0.0
    assert "C3" not in CONTROL_NAMES  # residuals are twin state, not driven controls


def test_rotate_aberrations_describes_the_same_probe_in_a_turned_frame() -> None:
    """|psi_ab(r)|^2 == |psi_ab'(R(-theta) r)|^2 with ab' = rotate_aberrations(ab, theta)."""
    from autoacem_optics.aberrations import rotate_aberrations
    from autoacem_optics.wave.grid import Grid
    from autoacem_optics.wave.probe import beam_indices, probe_coefficients

    # The identity is exact for a rotation-invariant aperture; a discrete beam
    # lattice is only invariant in the limit, so the cell is large (beam pitch
    # 1/L) and the residual falls as 1/L: 6.7% at L = 40 Å, 0.9% here.
    # The handedness this pins is not in doubt at any size: flipping all three
    # exponent signs together gives 235-242% error at every L from 40 to
    # 800 Å, which is what separates a wrong convention from this sampling
    # residual.
    grid = Grid(nx=1200, ny=1200, lx_a=400.0, ly_a=400.0)
    beams = beam_indices(grid, 80e3, 0.030)
    ab = Aberrations(c1_m=3e-9, a1_m=1.5e-9 + 0.5e-9j, b2_m=2e-7 + 1e-7j, a2_m=1e-7j)
    theta = np.radians(30.0)
    turned = rotate_aberrations(ab, theta)
    points = np.array([[0.7, 0.2], [-0.4, 0.9], [1.1, -0.6], [0.0, 1.3]])  # Å from the probe
    c, s = np.cos(theta), np.sin(theta)
    back = np.stack(
        [c * points[:, 0] + s * points[:, 1], -s * points[:, 0] + c * points[:, 1]], axis=1
    )

    def intensity(ab_: Aberrations, at: np.ndarray) -> np.ndarray:
        coeff = probe_coefficients(
            beams, 80e3, ab_, np.zeros((1, 2)), window_pixels=grid.pixels
        )[0]
        phase = np.exp(
            2j * np.pi * (np.outer(at[:, 0], beams.gx_inv_a) + np.outer(at[:, 1], beams.gy_inv_a))
        )
        return np.abs(phase @ coeff) ** 2

    assert np.allclose(intensity(ab, points), intensity(turned, back), rtol=0.03)
    assert rotate_aberrations(ab, 0.0) == ab
