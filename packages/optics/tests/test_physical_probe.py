"""Physical sampling, sign, finite support and the survey-scale focus signal."""

import numpy as np
import pytest

from autoacem_optics import Aberrations
from autoacem_optics.physical_probe import convolve_valid, physical_probe_kernel


def kernel(ab: Aberrations, **kwargs: object) -> np.ndarray:
    return physical_probe_kernel(ab, ht_v=80e3, aperture_rad=0.0214, **kwargs)


def test_survey_probe_resolves_the_geometric_disc_and_not_a_pixel_floor() -> None:
    p = kernel(Aberrations(c1_m=573e-9), pixel_size_m=600e-9 / 512)
    assert p.sum() == pytest.approx(1)
    assert p.min() >= 0
    assert not p.flags.writeable
    xy = (np.arange(len(p)) - len(p) // 2) * 600e-9 / 512
    radius = np.hypot(xy[:, None], xy[None, :])
    # A strongly defocused circular pupil approaches a uniform disc.
    r80 = radius.flat[
        np.argsort(radius, axis=None)[
            np.searchsorted(np.cumsum(p.ravel()[np.argsort(radius, axis=None)]), 0.8)
        ]
    ]
    assert r80 == pytest.approx(np.sqrt(0.8) * 0.0214 * 573e-9, rel=0.08)
    under = kernel(Aberrations(c1_m=-573e-9), pixel_size_m=600e-9 / 512)
    np.testing.assert_allclose(p, under, atol=1e-14)


def test_refinement_error_is_smaller_than_a_one_nm_defocus_signal() -> None:
    options = {"pixel_size_m": 600e-9 / 512, "support_radius_m": 20e-9, "max_grid_px": 4097}
    ab = Aberrations(c1_m=573e-9, a1_m=17e-9, b2_m=36e-9, a2_m=113e-9)
    coarse = kernel(ab, **options)
    refined = kernel(ab, **options, sampling_factor=2)
    assert abs(coarse - refined).sum() < 1e-4
    shifted = kernel(Aberrations(c1_m=574e-9), **options)
    start = kernel(Aberrations(c1_m=573e-9), **options)
    assert abs(shifted - start).sum() > 0.005


def test_source_spread_reduces_atomic_probe_peak_without_losing_flux() -> None:
    a = kernel(Aberrations(), pixel_size_m=0.025e-9, support_radius_m=4e-9)
    b = kernel(Aberrations(), pixel_size_m=0.025e-9, support_radius_m=4e-9, source_fwhm_m=0.1e-9)
    assert b.max() < 0.7 * a.max()
    assert b.sum() == pytest.approx(1)


def test_valid_convolution_uses_real_halo_and_preserves_odd_kernel_sign() -> None:
    image = np.zeros((15, 15))
    image[7, 7] = 1
    p = np.zeros((5, 5))
    p[2, 3] = 1  # a probe one pixel to the right of the scan coordinate
    scanned = convolve_valid(image, p[::-1, ::-1])
    assert np.unravel_index(scanned.argmax(), scanned.shape) == (5, 4)
    np.testing.assert_allclose(convolve_valid(np.ones((15, 15)), p), 1, atol=1e-14)
    image[0, 0] = 100  # cannot wrap onto the opposite edge of the valid view
    np.testing.assert_allclose(convolve_valid(image, p[::-1, ::-1]), scanned, atol=1e-14)


def test_memory_and_support_bounds_refuse_instead_of_clipping() -> None:
    with pytest.raises(ValueError, match="max_grid_px"):
        kernel(Aberrations(c1_m=1e-4), pixel_size_m=1e-9, max_grid_px=100)
    with pytest.raises(ValueError, match="ray-and-tail"):
        kernel(Aberrations(c1_m=573e-9), pixel_size_m=1e-9, support_radius_m=1e-9)


def test_chromatic_mixture_and_source_blur_commute_with_tilt_and_high_orders() -> None:
    from dataclasses import replace

    from autoacem_optics.wave.coherence import defocus_spread

    ab = Aberrations(
        c1_m=1.6e-9,
        a1_m=(3 - 2j) * 1e-9,
        b2_m=(5 - 7j) * 1e-9,
        a2_m=(15 + 4j) * 1e-9,
        c3_m=1e-5,
        c5_m=1e-3,
    )
    options = {
        "pixel_size_m": 0.04e-9,
        "support_radius_m": 4e-9,
        "source_fwhm_m": 0.06e-9,
        "tilt_rad": (0.4e-3, -0.2e-3),
    }
    spread = defocus_spread(0.4e-9, 7, ht_v=80e3, aperture_rad=0.0214)
    expected = sum(
        float(w) * kernel(replace(ab, c1_m=ab.c1_m + float(d)), **options)
        for d, w in zip(spread.defocus_offsets_m, spread.weights, strict=True)
    )
    actual = kernel(ab, **options, defocus_sigma_m=0.4e-9, defocus_points=7)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-12)
