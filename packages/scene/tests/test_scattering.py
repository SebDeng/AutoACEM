"""Single-atom scattering: cross sections, the single-event distribution, the disc kernel."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_scene import materials as m
from autoacem_scene import scattering as sc


def test_wavelength_and_gamma_are_the_relativistic_values():
    # Textbook: lambda(300 kV) = 1.9687 pm, lambda(80 kV) = 4.1757 pm; gamma = 1 + eV / mc^2.
    assert sc.wavelength_a(300e3) == pytest.approx(0.019687, rel=1e-4)
    assert sc.wavelength_a(80e3) == pytest.approx(0.041757, rel=1e-4)
    assert sc.gamma(300e3) == pytest.approx(1.0 + 300e3 / 510998.95)


@pytest.mark.parametrize(("ht_v", "mfp_nm"), [(300e3, 246.0), (80e3, 103.0)])
def test_amorphous_carbon_elastic_mean_free_path(ht_v, mfp_nm):
    # Computed with ``tem_optics``: a-C at
    # 2.0 g/cm3 has an elastic mean free path of ~246 nm at 300 kV and ~103 nm at 80 kV.
    mu_el, _ = sc.phase_mu(m.phase("a-C"), ht_v)
    assert 1.0 / mu_el == pytest.approx(mfp_nm, rel=0.03)


def test_partial_cross_sections_add_up_and_match_the_differential_one():
    # Self-consistency: sigma(0, b) + sigma(b, max) = sigma, and the integral of
    # 2 pi theta dsigma/dOmega over theta reproduces sigma (independent trapezoid).
    for z in (6, 14, 42, 79):
        total = sc.elastic_sigma_a2(z, 300e3)
        b = 0.061
        assert sc.elastic_sigma_a2(z, 300e3, 0.0, b) + sc.elastic_sigma_a2(
            z, 300e3, b
        ) == pytest.approx(total, rel=2e-3)
        th = np.linspace(0.0, sc.THETA_MAX_RAD, 400_001)
        w = 2.0 * math.pi * th * sc.dsigma_domega(z, 300e3, th)
        assert float(np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(th))) == pytest.approx(total, rel=2e-3)
    # Heavier atoms scatter more, and more at high angle.
    s = [sc.elastic_sigma_a2(z, 300e3) for z in (6, 14, 42, 79)]
    assert s == sorted(s)


def test_lenz_inelastic_model():
    # Lenz (tem_optics conventions): sigma_in = 20/Z sigma_el; theta_E = 13.5 Z eV / (2 E0).
    assert sc.inelastic_sigma_a2(6, 300e3) == pytest.approx(
        20.0 / 6.0 * sc.elastic_sigma_a2(6, 300e3)
    )
    assert sc.inelastic_angle_rad(6, 300e3) == pytest.approx(13.5 * 6 / 600e3)
    # The halo is cut at 10 mrad: nothing lost at or past the cut, everything at 0.
    assert sc.inelastic_fraction_outside(6, 300e3, 10e-3) == 0.0
    assert sc.inelastic_fraction_outside(6, 300e3, 30e-3) == 0.0
    assert sc.inelastic_fraction_outside(6, 300e3, 0.0) == 1.0
    f = [sc.inelastic_fraction_outside(6, 300e3, b) for b in (1e-4, 1e-3, 2.9e-3, 9e-3)]
    assert f == sorted(f, reverse=True) and 0.0 < f[-1] < f[0] < 1.0


def test_graphene_event_rates():
    # Computed with ``tem_optics``: graphene 1L at 300 kV has
    # M_el = 0.0015 and M_in = 0.0051 events per electron.
    mu_el, mu_in = sc.phase_mu(m.phase("graphene"), 300e3)
    assert mu_el == pytest.approx(0.0015, rel=0.05)
    assert mu_in == pytest.approx(0.0051, rel=0.05)


def test_monolayer_mos2_haadf_fraction_single_scattering():
    # Computed with ``tem_optics``: MoS2 1L, HAADF 61-200
    # mrad, alpha 30 mrad, 80 kV, single scattering -> 4.56e-3 (wave twin: 4.28e-3).
    # Integrated here directly: (1 - e^-M) * sum n sigma_det / sum n sigma.
    p = m.phase("MoS2")
    th = np.geomspace(1e-7, sc.THETA_MAX_RAD, 20_001)
    k = sc.disc_annulus_fraction(th, 30e-3, 61e-3, 200e-3)
    lt = np.log(th)

    def integ(y):
        w = 2.0 * math.pi * th * th * y
        return float(np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(lt)))

    det = sum(n * integ(sc.dsigma_domega(z, 80e3, th) * k) for z, n in p.composition)
    mu = sc.phase_mu(p, 80e3)[0]
    assert (1.0 - math.exp(-mu)) * det / mu == pytest.approx(4.56e-3, rel=0.10)


def test_direct_beam_overlap_on_survey_rings():
    # Computed: alpha 30 mrad on typical survey rings:
    # DF-S 10.13-51.71 mrad K = 0.886, BF-S 0-9.81 mrad K = 0.107, HAADF 61-200 K = 0.
    assert float(sc.disc_annulus_fraction(0.0, 30e-3, 10.13e-3, 51.71e-3)) == pytest.approx(
        0.886, abs=1e-3
    )
    assert float(sc.disc_annulus_fraction(0.0, 30e-3, 0.0, 9.81e-3)) == pytest.approx(
        0.107, abs=1e-3
    )
    assert float(sc.disc_annulus_fraction(0.0, 30e-3, 61e-3, 200e-3)) == 0.0
    # BF-S is exactly (9.81 / 30)^2 of the disc when centred.
    assert float(sc.disc_annulus_fraction(0.0, 30e-3, 0.0, 9.81e-3)) == pytest.approx(
        (9.81 / 30.0) ** 2, rel=1e-12
    )


def test_disc_annulus_fraction_against_sampled_discs():
    # Brute force: uniform points in a disc of radius alpha centred at d, counted in the ring.
    rng = np.random.default_rng(1)
    n = 400_000
    r = 30e-3 * np.sqrt(rng.random(n))
    ph = rng.random(n) * 2.0 * math.pi
    for d in (0.0, 5e-3, 25e-3, 40e-3, 80e-3, 150e-3):
        rad = np.hypot(d + r * np.cos(ph), r * np.sin(ph))
        for b1, b2 in ((0.0, 9.81e-3), (10.13e-3, 51.71e-3), (61e-3, 200e-3)):
            ref = float(np.mean((rad >= b1) & (rad < b2)))
            got = float(sc.disc_annulus_fraction(d, 30e-3, b1, b2))
            assert got == pytest.approx(ref, abs=4e-3)


def test_disc_annulus_fraction_partitions_and_limits():
    d = np.linspace(0.0, 0.3, 301)
    whole = sc.disc_annulus_fraction(d, 30e-3, 0.0, math.inf)
    np.testing.assert_allclose(whole, 1.0)
    parts = sum(
        sc.disc_annulus_fraction(d, 30e-3, b1, b2)
        for b1, b2 in ((0.0, 0.02), (0.02, 0.07), (0.07, 0.2), (0.2, math.inf))
    )
    np.testing.assert_allclose(parts, 1.0, atol=1e-12)
    # A point probe is the indicator of the annulus.
    np.testing.assert_array_equal(
        sc.disc_annulus_fraction(np.array([0.005, 0.02, 0.05]), 0.0, 0.01, 0.03), [0.0, 1.0, 0.0]
    )


def test_ring_kernel_with_a_descan_offset_against_sampling():
    # Brute force: disc centred at (offset, 0), plus a scattering angle theta of random azimuth.
    rng = np.random.default_rng(2)
    n = 400_000
    r = 30e-3 * np.sqrt(rng.random(n))
    ph = rng.random(n) * 2.0 * math.pi
    az = rng.random(n) * 2.0 * math.pi
    off = 6e-3
    thetas = np.array([0.0, 10e-3, 40e-3, 70e-3, 120e-3])
    got = sc.ring_kernel(thetas, 30e-3, 10.13e-3, 51.71e-3, off)
    for t, g in zip(thetas, got, strict=True):
        x = off + r * np.cos(ph) + t * np.cos(az)
        y = r * np.sin(ph) + t * np.sin(az)
        rad = np.hypot(x, y)
        ref = float(np.mean((rad >= 10.13e-3) & (rad < 51.71e-3)))
        assert g == pytest.approx(ref, abs=4e-3)
    # No offset: the plain disc kernel.
    np.testing.assert_array_equal(
        sc.ring_kernel(thetas, 30e-3, 61e-3, 200e-3),
        sc.disc_annulus_fraction(thetas, 30e-3, 61e-3, 200e-3),
    )


def test_angle_sampler_draws_the_single_event_distribution():
    p = m.phase("MoS2")
    draw = sc.angle_sampler(p, 300e3, np.random.default_rng(3))
    theta = draw(400_000)
    assert theta.min() > 0.0 and theta.max() <= sc.THETA_MAX_RAD * (1 + 1e-12)
    for b in (2e-3, 10e-3, 30e-3, 61e-3, 200e-3):
        assert float(np.mean(theta < b)) == pytest.approx(
            float(sc.single_event_fraction(p, 300e3, b)), abs=3e-3
        )
    # The CDF is the cross-section ratio: fraction below b = sigma(< b) / sigma.
    for z_phase in ("graphene", "Au"):
        q = m.phase(z_phase)
        ((z, _),) = q.composition
        assert float(sc.single_event_fraction(q, 300e3, 30e-3)) == pytest.approx(
            sc.elastic_sigma_a2(z, 300e3, 0.0, 30e-3) / sc.elastic_sigma_a2(z, 300e3), abs=2e-3
        )
    # Deterministic for a given generator state.
    a = sc.angle_sampler(p, 300e3, np.random.default_rng(9))(1000)
    b = sc.angle_sampler(p, 300e3, np.random.default_rng(9))(1000)
    np.testing.assert_array_equal(a, b)
