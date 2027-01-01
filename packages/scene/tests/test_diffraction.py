"""Diffraction contrast: orientations, excitation errors, two-beam theory, bend contours, STEM."""

from __future__ import annotations

import math

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene import crystals as cx
from autoacem_scene import diffraction as df
from autoacem_scene.scattering import disc_annulus_fraction, wavelength_a
from autoacem_scene.types import Grid, StemDetector

SI = cx.crystal("Si")
HT = 300e3
#: Typical survey rings at 300 kV.
COLUMN_DETECTORS = (
    StemDetector("HAADF", 0.061, 0.200),
    StemDetector("DF-S", 0.01013, 0.05171),
    StemDetector("BF-S", 0.0, 0.00981),
)


def _g220_along_x() -> tuple[np.ndarray, cx.Reflections]:
    """Si on [001], turned so that g = 220 lies along +x, and the reflection itself."""
    u = df.orientation_from_zone(SI, (0, 0, 1), -math.pi / 4.0)
    return u, cx.reflections_for(SI, [(2, 2, 0)], HT)


def _hw_reference(s: float, xi: float, t: float, a: float) -> float:
    """Howie-Whelan two-beam equations solved by eigen-decomposition (independent of the code).

    d/dz (phi_0, phi_g) = i pi [[0, q], [q, 2 s]] (phi_0, phi_g), q = (1 + i a) / xi, with the
    mean absorption removed; returns |phi_g|^2 / (|phi_g|^2 + <|phi_0|^2>_{+-s}).
    """

    def solve(s_: float) -> tuple[float, float]:
        q = (1.0 + 1j * a) / xi
        m = 1j * math.pi * np.array([[0.0, q], [q, 2.0 * s_]])
        lam, vec = np.linalg.eig(m)
        phi = vec @ (np.exp(lam * t) * np.linalg.solve(vec, np.array([1.0, 0.0])))
        return abs(phi[1]) ** 2, abs(phi[0]) ** 2

    ig, i0 = solve(s)
    _, i0_minus = solve(-s)
    return ig / (ig + 0.5 * (i0 + i0_minus))


# --------------------------------------------------------------------------- orientation


@pytest.mark.parametrize(
    ("name", "zone"), [("Si", (0, 0, 1)), ("Si", (0, 1, 1)), ("Si", (1, 1, 2)), ("Mo", (1, 1, 1))]
)
def test_orientation_is_a_rotation_putting_the_zone_on_the_beam(name, zone):
    cr = cx.crystal(name)
    for inplane in (0.0, 0.7):
        u = df.orientation_from_zone(cr, zone, inplane)
        np.testing.assert_allclose(u @ u.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(u) == pytest.approx(1.0)
        z = np.asarray(zone, dtype=float) @ cx.direct_basis(cr)
        np.testing.assert_allclose(u @ (z / np.linalg.norm(z)), [0.0, 0.0, 1.0], atol=1e-12)
    # Zone law: a reflection with g . [uvw] = 0 lies in the plane normal to the beam.
    refl = cx.low_order_reflections(cr, HT, 0.8, max_count=None)
    in_zone = refl.hkl @ np.asarray(zone) == 0
    gz = (refl.g @ df.orientation_from_zone(cr, zone, 0.3).T)[:, 2]
    assert np.any(in_zone)
    np.testing.assert_allclose(gz[in_zone], 0.0, atol=1e-12)
    assert np.all(np.abs(gz[~in_zone]) > 1e-3)


def test_inplane_angle_turns_the_crystal_about_the_beam():
    u0 = df.orientation_from_zone(SI, (0, 0, 1))
    np.testing.assert_allclose(u0 @ [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], atol=1e-12)  # 100 on +x
    u, refl = _g220_along_x()
    g_lab = refl.g[0] @ u.T
    np.testing.assert_allclose(g_lab / np.linalg.norm(g_lab), [1.0, 0.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError):
        df.orientation_from_zone(SI, (0, 0, 0))


def test_tilt_matrix_and_rows_agree_and_follow_the_sign_convention():
    t = df.tilt_matrix(0.2, 0.0)
    assert (t @ [0.0, 0.0, 1.0])[0] > 0.0  # +tilt_x turns the normal towards +x
    t = df.tilt_matrix(0.0, 0.2)
    assert (t @ [0.0, 0.0, 1.0])[1] > 0.0  # +tilt_y towards +y
    rng = np.random.default_rng(3)
    tx = rng.uniform(-0.3, 0.3, 50)
    ty = rng.uniform(-0.3, 0.3, 50)
    rx, ry, rz = df.tilt_rows(tx, ty)
    for k in range(50):
        m = df.tilt_matrix(tx[k], ty[k])
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose([rx[k], ry[k], rz[k]], m[2], atol=1e-6)


def test_tilt_from_height_is_minus_the_slope():
    n, pix = 64, 5e-9
    x = (np.arange(n) - n / 2 + 0.5) * pix
    h = np.broadcast_to(2.0e5 * x[None, :] ** 2, (n, n)) + 0.01 * x[:, None]  # bowl in x, ramp y
    tx, ty = df.tilt_from_height(h, pix)
    assert tx.dtype == np.float32 and tx.shape == (n, n)
    np.testing.assert_allclose(
        tx[:, 1:-1], np.broadcast_to(-4.0e5 * x[None, 1:-1], (n, n - 2)), rtol=1e-5, atol=1e-9
    )
    np.testing.assert_allclose(ty, -0.01, rtol=1e-5)
    with pytest.raises(ValueError):
        df.tilt_from_height(np.zeros(5), pix)


def test_orientation_in_view_follows_the_grid_rotation_and_mirror():
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.4)
    g = cx.g_vectors(SI, (1, 1, -1))
    world = u @ g
    for grid in (
        Grid(nx=8, ny=8, pixel_m=1e-9, rotation_rad=0.9),
        Grid(nx=8, ny=8, pixel_m=1e-9, rotation_rad=-2.1, mirror=True),
    ):
        view = df.orientation_in_view(u, grid) @ g
        # A world direction maps to view pixel offsets as world_to_pixel maps positions.
        c0, r0 = grid.world_to_pixel(0.0, 0.0)
        c1, r1 = grid.world_to_pixel(world[0] * grid.pixel_m, world[1] * grid.pixel_m)
        np.testing.assert_allclose([c1 - c0, r1 - r0], view[:2], atol=1e-9)
        assert view[2] == pytest.approx(world[2])


# --------------------------------------------------------------------------- excitation errors


def test_excitation_errors_match_the_ewald_sphere_for_large_tilts():
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.3)
    refl = cx.low_order_reflections(SI, HT, 0.75, max_count=None)
    rng = np.random.default_rng(7)
    tx = rng.uniform(-0.26, 0.26, (4, 5))  # up to 15 degrees each way
    ty = rng.uniform(-0.26, 0.26, (4, 5))
    s = df.excitation_errors(refl, u, tx, ty, HT)
    assert s.shape == (len(refl), 4, 5) and s.dtype == np.float32
    k = 1.0 / wavelength_a(HT)
    for i in range(4):
        for j in range(5):
            g_lab = refl.g @ (df.tilt_matrix(tx[i, j], ty[i, j]) @ u).T
            kg = g_lab + np.array([0.0, 0.0, k])
            ref = (k * k - np.einsum("ij,ij->i", kg, kg)) / (2.0 * k)
            np.testing.assert_allclose(s[:, i, j], ref, atol=2e-7)


def test_excitation_error_vanishes_at_the_bragg_tilt():
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    s = df.excitation_errors(refl, u, [theta_b, 0.0, -theta_b], 0.0, HT)[0]
    assert abs(s[0]) < 1e-7
    half_lg2 = 0.5 * wavelength_a(HT) * float(np.sum(refl.g[0] ** 2))
    assert s[1] == pytest.approx(-half_lg2, rel=1e-5)  # on the zone: outside the sphere
    assert s[2] == pytest.approx(-2.0 * half_lg2, rel=1e-4)


# --------------------------------------------------------------------------- two-beam


def test_pendelloesung_at_s_zero_has_period_xi():
    xi = 873.0
    t = np.linspace(0.0, 3.0 * xi, 301)
    i_g = df.two_beam(0.0, xi, t, absorption_ratio=0.0)
    np.testing.assert_allclose(i_g, np.sin(math.pi * t / xi) ** 2, atol=1e-12)
    # With absorption the s = 0 share is (sin^2 a + sinh^2 b) / (1 + 2 sinh^2 b), b = A a.
    a_ratio = 0.1
    av = math.pi * t / xi
    ref = (np.sin(av) ** 2 + np.sinh(a_ratio * av) ** 2) / (1.0 + 2.0 * np.sinh(a_ratio * av) ** 2)
    np.testing.assert_allclose(df.two_beam(0.0, xi, t, a_ratio), ref, atol=1e-12)
    assert float(df.two_beam(0.0, xi, 40.0 * xi, a_ratio)) == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize("a_ratio", [0.0, 0.1, 0.3])
def test_two_beam_matches_the_howie_whelan_equations(a_ratio):
    xi = 600.0
    for s in (0.0, 4e-4, -4e-4, 1.5e-3, -6e-3):
        for t in (50.0, 420.0, 1300.0, 4000.0):
            assert float(df.two_beam(s, xi, t, a_ratio)) == pytest.approx(
                _hw_reference(s, xi, t, a_ratio), abs=1e-10
            )


def test_two_beam_is_symmetric_in_s_and_a_fraction():
    rng = np.random.default_rng(11)
    s = rng.uniform(-0.02, 0.02, 20000)
    xi = rng.uniform(150.0, 1500.0, 20000)
    t = rng.uniform(0.0, 20000.0, 20000)
    for a_ratio in (0.0, 0.1, 0.5):
        i_plus = df.two_beam(s, xi, t, a_ratio)
        np.testing.assert_allclose(i_plus, df.two_beam(-s, xi, t, a_ratio), atol=1e-12)
        assert np.all(i_plus >= 0.0) and np.all(i_plus <= 1.0)


def test_two_beam_reduces_to_kinematic_theory_far_from_bragg_in_thin_crystals():
    xi, t = 800.0, 20.0
    s = np.array([0.02, 0.035, -0.045])  # |s xi| >= 16: dynamical corrections ~ 1 / w^2
    kin = (np.sin(math.pi * t * s) / (s * xi)) ** 2
    np.testing.assert_allclose(df.two_beam(s, xi, t, 0.0), kin, rtol=0.01)


def _hw_amplitudes(s: float, xi: float, t: float, a: float) -> tuple[float, float]:
    """|phi_0|^2, |phi_g|^2 of the Howie-Whelan equations (mean absorption removed), by eig."""
    q = (1.0 + 1j * a) / xi
    m = 1j * math.pi * np.array([[0.0, q], [q, 2.0 * s]])
    lam, vec = np.linalg.eig(m)
    phi = vec @ (np.exp(lam * t) * np.linalg.solve(vec, np.array([1.0, 0.0])))
    return abs(phi[0]) ** 2, abs(phi[1]) ** 2


@pytest.mark.parametrize("a_ratio", [0.0, 0.1, 0.3])
def test_two_beam_intensities_solve_the_howie_whelan_equations(a_ratio):
    xi = 600.0
    for s in (0.0, 4e-4, -4e-4, 1.5e-3, -6e-3, 2e-2):
        for t in (50.0, 420.0, 1300.0, 4000.0):
            t0, tg = df.two_beam_intensities(s, xi, t, a_ratio)
            r0, rg = _hw_amplitudes(s, xi, t, a_ratio)
            assert float(t0) == pytest.approx(r0, rel=1e-9, abs=1e-12)
            assert float(tg) == pytest.approx(rg, rel=1e-9, abs=1e-12)


def test_two_beam_intensities_asymmetry_absorption_and_limits():
    xi = 900.0
    rng = np.random.default_rng(13)
    s = rng.uniform(-0.01, 0.01, 5000)
    t = rng.uniform(0.0, 6000.0, 5000)
    # Without absorption: unitary, and the symmetric share is the same thing.
    t0, tg = df.two_beam_intensities(s, xi, t, 0.0)
    np.testing.assert_allclose(t0 + tg, 1.0, atol=1e-12)
    np.testing.assert_allclose(tg, df.two_beam(s, xi, t, 0.0), atol=1e-12)
    # With absorption: DF symmetric in s, BF not; brighter for s > 0 (the weakly absorbed
    # Bloch wave dominates there).
    t0p, tgp = df.two_beam_intensities(s, xi, t, 0.1)
    t0m, tgm = df.two_beam_intensities(-s, xi, t, 0.1)
    np.testing.assert_allclose(tgp, tgm, rtol=1e-12, atol=1e-15)
    w = np.abs(s) * xi
    clear = (w > 0.3) & (t > 0.5 * xi)
    assert np.all(np.where(s[clear] > 0, t0p[clear] - t0m[clear], t0m[clear] - t0p[clear]) > 0)
    # The symmetric share is T_g over T_g plus the +-s mean of T_0.
    np.testing.assert_allclose(
        df.two_beam(s, xi, t, 0.1), tgp / (tgp + 0.5 * (t0p + t0m)), rtol=1e-10
    )
    # s = 0: T_0 + T_g = cosh(2 pi A tau) (the Borrmann gain); far out T_0 - 1 ~ 2 pi A tau / w.
    tau = 3.0
    t0, tg = df.two_beam_intensities(0.0, xi, tau * xi, 0.1)
    assert float(t0 + tg) == pytest.approx(math.cosh(2.0 * math.pi * 0.1 * tau), rel=1e-12)
    far = 200.0
    t0p, _ = df.two_beam_intensities(far / xi, xi, tau * xi, 0.1)
    t0m, _ = df.two_beam_intensities(-far / xi, xi, tau * xi, 0.1)
    assert float(t0p - 1.0) == pytest.approx(2.0 * math.pi * 0.1 * tau / far, rel=0.02)
    assert float(t0m - 1.0) == pytest.approx(-2.0 * math.pi * 0.1 * tau / far, rel=0.02)
    # Forbidden reflections never diffract; dtypes follow the inputs; absurd thickness is finite.
    assert df.two_beam_intensities(0.0, math.inf, 500.0) == (1.0, 0.0)
    t0, tg = df.two_beam_intensities(np.float32(1e-4), np.float32(600.0), np.float32(300.0))
    assert t0.dtype == np.float32 and tg.dtype == np.float32
    t0, tg = df.two_beam_intensities(0.0, 600.0, 1e12)
    assert math.isfinite(float(t0)) and math.isfinite(float(tg))


def test_two_beam_edge_cases_and_dtypes():
    assert float(df.two_beam(0.0, math.inf, 500.0)) == 0.0  # forbidden reflection
    assert float(df.two_beam(0.0, 600.0, -50.0)) == 0.0  # negative thickness counts as none
    out32 = df.two_beam(np.float32(1e-4), np.float32(600.0), np.float32(300.0))
    assert out32.dtype == np.float32
    assert df.two_beam(1e-4, 600.0, 300.0).dtype == np.float64
    with pytest.raises(ValueError):
        df.two_beam(0.0, 600.0, 300.0, absorption_ratio=1.0)


def test_rocking_curve_half_width_is_one_over_g_xi():
    # Thickness-averaged (no absorption) the curve is 1 / (2 (1 + w^2)): half maximum at
    # |w| = 1, i.e. an angular half-width of 1 / (g xi) around the Bragg tilt.
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    xi = float(refl.xi_a[0])
    g = float(np.linalg.norm(refl.g[0]))
    delta = np.linspace(-0.02, 0.02, 4001)
    s = df.excitation_errors(refl, u, theta_b + delta, 0.0, HT)[0].astype(np.float64)
    t = np.linspace(5.0 * xi, 9.0 * xi, 801)
    curve = df.two_beam(s[:, None], xi, t[None, :], 0.0).mean(axis=1)
    above = delta[curve >= 0.5 * curve.max()]
    hwhm = 0.5 * (above.max() - above.min())
    assert hwhm == pytest.approx(1.0 / (g * xi), rel=0.25)


# --------------------------------------------------------------------------- TEM


def test_tem_kernel_agrees_with_two_beam_for_one_reflection():
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    tx = np.linspace(theta_b - 0.01, theta_b + 0.01, 257)[None, :].repeat(3, axis=0)
    t_nm = np.array([[25.0], [111.0], [260.0]])
    for a_ratio in (0.0, 0.1):
        bf, dark = df.bend_contrast(
            SI, u, HT, t_nm, tx, 0.0, 1e-3, refl, a_ratio, bf_model="symmetric"
        )
        s = df.excitation_errors(refl, u, tx, 0.0, HT)[0].astype(np.float64)
        ref = df.two_beam(s, float(refl.xi_a[0]), 10.0 * t_nm, a_ratio)
        np.testing.assert_allclose(bf, 1.0 - ref, atol=5e-5)
        np.testing.assert_allclose(dark[(2, 2, 0)], ref, atol=5e-5)
        assert bf.dtype == np.float32 and bf.shape == (3, 257)


@pytest.mark.parametrize("a_ratio", [0.0, 0.05, 0.1, 0.3])
def test_tem_dynamical_kernel_is_the_textbook_two_beam_solution(a_ratio):
    # One reflection outside the acceptance: BF = T_0 (asymmetric), DF = T_g; inside: T_0 + T_g.
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    tx = np.linspace(theta_b - 0.01, theta_b + 0.01, 257)[None, :].repeat(4, axis=0)
    t_nm = np.array([[25.0], [111.0], [260.0], [700.0]])
    s = df.excitation_errors(refl, u, tx, 0.0, HT)[0].astype(np.float64)
    t0, tg = df.two_beam_intensities(s, float(refl.xi_a[0]), 10.0 * t_nm, a_ratio)
    for acceptance, ref in ((1e-3, t0), (0.05, t0 + tg)):
        bf, dark = df.bend_contrast(
            SI, u, HT, t_nm, tx, 0.0, acceptance, refl, a_ratio, borrmann=True
        )
        np.testing.assert_allclose(bf, ref, rtol=1e-4, atol=5e-5)
        np.testing.assert_allclose(dark[(2, 2, 0)], tg, rtol=1e-4, atol=5e-5)
        clipped, dark_c = df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, acceptance, refl, a_ratio)
        np.testing.assert_allclose(clipped, np.minimum(ref, 1.0), rtol=1e-4, atol=5e-5)
        np.testing.assert_allclose(dark_c[(2, 2, 0)], np.minimum(tg, 1.0), rtol=1e-4, atol=5e-5)
        assert clipped.max() <= 1.0 and clipped.min() >= 0.0
    if a_ratio == 0.0:  # without absorption the two models are one
        dyn, _ = df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, 1e-3, refl, 0.0)
        sym, _ = df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, 1e-3, refl, 0.0, bf_model="symmetric")
        np.testing.assert_array_equal(dyn, sym)


def _first_fringe_minimum(a: float) -> float:
    """tau of the first BF minimum at s = 0, x = 2 pi tau, by bisection in float64.

    d/dx [cos x / cosh(a x)] = -g(x) / cosh(a x)^2 with g = sin x cosh(a x) + a cos x
    sinh(a x); g > 0 at pi/2 and g < 0 just past pi, with one root between.
    """
    def g(x: float) -> float:
        return math.sin(x) * math.cosh(a * x) + a * math.cos(x) * math.sinh(a * x)

    lo, hi = 0.5 * math.pi + 1e-9, math.pi + 1e-9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(lo) * g(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi) / (2.0 * math.pi)


def test_first_fringe_minimum_root():
    assert _first_fringe_minimum(0.0) == pytest.approx(0.5, abs=1e-9)
    shift = _first_fringe_minimum(0.1) / 0.5 - 1.0
    assert -0.011 < shift < -0.008  # ~ -a tanh(a pi) / pi = -0.97%


def test_thickness_fringes_along_a_wedge_are_one_xi_apart():
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    xi_nm = float(refl.xi_a[0]) / 10.0
    t_nm = np.linspace(0.0, 4.2 * xi_nm, 4000)
    for a_ratio in (0.0, 0.1):
        bf, _ = df.bend_contrast(
            SI, u, HT, t_nm, theta_b, 0.0, 1e-3, refl, a_ratio, bf_model="symmetric"
        )
        inner = bf[1:-1]
        minima = np.flatnonzero((inner < bf[:-2]) & (inner <= bf[2:])) + 1
        positions = t_nm[minima]
        assert len(positions) == 4
        np.testing.assert_allclose(np.diff(positions), xi_nm, rtol=0.01)
        # At s = 0 the symmetric share's BF minima are the minima of
        # r = cos(2 pi tau) / cosh(2 pi a tau): tan(2 pi tau) = -a tanh(2 pi a tau). Without
        # absorption that is tau = 1/2; with a = 0.1 it is ~1% earlier, so 0.5 xi is the
        # wrong expectation there (it failed on Linux by one grid step). Compare with the
        # root, to within 1.5 samples of the grid.
        np.testing.assert_allclose(
            positions[0], _first_fringe_minimum(a_ratio) * xi_nm, atol=1.5 * (t_nm[1] - t_nm[0])
        )
    # Dynamical (default) model at s = 0: without absorption the same cos^2 fringes; with it,
    # BF = (cosh(2 pi A tau) + cos(2 pi tau)) / 2, fringes of period xi on a rising envelope.
    bf0, _ = df.bend_contrast(SI, u, HT, t_nm, theta_b, 0.0, 1e-3, refl, 0.0)
    np.testing.assert_allclose(bf0, np.cos(math.pi * t_nm / xi_nm) ** 2, atol=5e-5)
    tau = t_nm / xi_nm
    ref = 0.5 * (np.cosh(2.0 * math.pi * 0.1 * tau) + np.cos(2.0 * math.pi * tau))
    bfa, _ = df.bend_contrast(SI, u, HT, t_nm, theta_b, 0.0, 1e-3, refl, 0.1, borrmann=True)
    np.testing.assert_allclose(bfa, ref, rtol=1e-4, atol=5e-5)
    oscillating = 2.0 * bfa - np.cosh(2.0 * math.pi * 0.1 * tau)
    minima = (
        np.flatnonzero(
            (oscillating[1:-1] < oscillating[:-2]) & (oscillating[1:-1] <= oscillating[2:])
        )
        + 1
    )
    np.testing.assert_allclose(np.diff(t_nm[minima]), xi_nm, rtol=0.01)
    clipped, _ = df.bend_contrast(SI, u, HT, t_nm, theta_b, 0.0, 1e-3, refl, 0.1)
    np.testing.assert_allclose(clipped, np.minimum(ref, 1.0), rtol=1e-4, atol=5e-5)


def test_contours_of_a_curved_crystal_sit_at_the_bragg_tilts():
    # tilt_x = kappa * x: +g reaches Bragg at x = theta_B / kappa, -g at -theta_B / kappa.
    u = df.orientation_from_zone(SI, (0, 0, 1), -math.pi / 4.0)
    refl = cx.reflections_for(SI, [(2, 2, 0), (-2, -2, 0)], HT)
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    n = 512
    x_px = np.arange(n) - n / 2 + 0.5
    kappa = theta_b / 100.3  # rad per pixel
    tx = np.broadcast_to(kappa * x_px[None, :], (8, n))
    t_nm = 0.5 * float(refl.xi_a[0]) / 10.0  # thickness xi/2: one peak, at s = 0
    bf, dark = df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, 2e-3, refl, bf_model="symmetric")
    row = bf[3]
    right = x_px[n // 2 + np.argmin(row[n // 2 :])]
    left = x_px[np.argmin(row[: n // 2])]
    assert abs(right - 100.3) <= 1.0
    assert abs(left + 100.3) <= 1.0
    assert row.min() < 0.2
    assert dark[(2, 2, 0)][3, n // 2 + 100] > dark[(-2, -2, 0)][3, n // 2 + 100]


def test_dynamical_contours_of_a_curved_crystal_sit_at_bragg_and_are_bright_outside():
    u = df.orientation_from_zone(SI, (0, 0, 1), -math.pi / 4.0)
    refl = cx.reflections_for(SI, [(2, 2, 0), (-2, -2, 0)], HT)
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    xi = float(refl.xi_a[0])
    g = float(np.linalg.norm(refl.g[0]))
    n = 512
    x_px = np.arange(n) - n / 2 + 0.5
    kappa = theta_b / 100.3  # rad per pixel: +g at Bragg at x = 100.3, -g at -100.3
    tx = kappa * x_px
    # Without absorption the BF contours sit at the Bragg tilts; with it the DF peaks still do.
    bf0, _ = df.bend_contrast(SI, u, HT, 0.5 * xi / 10.0, tx, 0.0, 2e-3, refl, 0.0)
    assert abs(x_px[n // 2 + np.argmin(bf0[n // 2 :])] - 100.3) <= 1.0
    assert abs(x_px[np.argmin(bf0[: n // 2])] + 100.3) <= 1.0
    _, dark = df.bend_contrast(SI, u, HT, 0.5 * xi / 10.0, tx, 0.0, 2e-3, refl)
    assert abs(x_px[np.argmax(dark[(2, 2, 0)])] - 100.3) <= 1.0
    assert abs(x_px[np.argmax(dark[(-2, -2, 0)])] + 100.3) <= 1.0
    # One xi thick: the BF rocking curve is asymmetric, s > 0 bright (0.92 at w = +1, 0.31 at
    # w = -1); s grows with the tilt for +g and against it for -g, so both contours are bright
    # on their outer side.
    dx = 1.0 / (g * xi * kappa)  # pixels per unit w
    pair, _ = df.bend_contrast(SI, u, HT, xi / 10.0, tx, 0.0, 2e-3, refl)
    for hkl, centre, outward in (((2, 2, 0), 100.3, 1.0), ((-2, -2, 0), -100.3, -1.0)):
        one, _ = df.bend_contrast(
            SI, u, HT, xi / 10.0, tx, 0.0, 2e-3, cx.reflections_for(SI, [hkl], HT)
        )
        assert np.interp(centre + outward * dx, x_px, one) == pytest.approx(0.918, abs=0.01)
        assert np.interp(centre - outward * dx, x_px, one) == pytest.approx(0.306, abs=0.01)
        # With the Friedel partner, whose own 1/|w| tail (it is ~6 widths off Bragg on its
        # dark side there) dims the bright side by ~10%, the order stays.
        bright = np.interp(centre + outward * dx, x_px, pair)
        assert bright > 0.75 and bright - np.interp(centre - outward * dx, x_px, pair) > 0.4


def test_anomalous_gains_do_not_compound_but_balance_the_losses():
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    xi = float(refl.xi_a[0])
    # The same reflection twice, at Bragg, 5 xi thick, inside the acceptance (B = 1): the
    # product of the two gains would be cosh(pi)^2 = 134; the bound keeps the single gain.
    twice = cx.reflections_for(SI, [(2, 2, 0), (2, 2, 0)], HT)
    bf, _ = df.bend_contrast(SI, u, HT, 5.0 * xi / 10.0, theta_b, 0.0, 0.05, twice, borrmann=True)
    assert float(bf) == pytest.approx(math.cosh(2.0 * math.pi * 0.1 * 5.0), rel=1e-3)
    # One reflection gaining (+g at w = +1) and one losing (-g, ~6 widths off on its dark
    # side), both outside: exactly the product of their transmissions.
    pair = cx.reflections_for(SI, [(2, 2, 0), (-2, -2, 0)], HT)
    g = float(np.linalg.norm(refl.g[0]))
    tilt = theta_b + 1.0 / (g * xi)
    s = df.excitation_errors(pair, u, tilt, 0.0, HT).astype(np.float64)
    t0, tg = df.two_beam_intensities(s, pair.xi_a, 1.5 * xi, 0.1)
    assert t0[0] + tg[0] > 1.0 > t0[1] + tg[1]
    bf, _ = df.bend_contrast(SI, u, HT, 1.5 * xi / 10.0, tilt, 0.0, 1e-3, pair, borrmann=True)
    assert float(bf) == pytest.approx(float(t0[0] * t0[1]), rel=1e-4)


def test_bright_field_factor_stays_in_zero_one_for_any_tilt_and_thickness():
    rng = np.random.default_rng(5)
    shape = (64, 96)
    tx = rng.uniform(-0.26, 0.26, shape)
    ty = rng.uniform(-0.26, 0.26, shape)
    t_nm = rng.uniform(0.0, 600.0, shape)
    for name, zone in (("Si", (0, 1, 1)), ("Au", (0, 0, 1)), ("SrTiO3", (0, 0, 1))):
        cr = cx.crystal(name)
        u = df.orientation_from_zone(cr, zone, 0.1)
        refl = cx.low_order_reflections(cr, HT, 0.9, max_count=None)
        bf, dark = df.bend_contrast(cr, u, HT, t_nm, tx, ty, 3e-3, refl, bf_model="symmetric")
        assert np.all(bf >= 0.0) and np.all(bf <= 1.0)
        total = np.sum(list(dark.values()), axis=0)
        assert np.all(total <= 1.0 + 1e-5)
        outside = np.sum(
            [dark[k] for k, tt in zip(refl.keys, refl.two_theta_rad) if tt >= 3e-3], axis=0
        )
        np.testing.assert_allclose(bf, 1.0 - outside, atol=1e-5)
        dyn, dark = df.bend_contrast(cr, u, HT, t_nm, tx, ty, 3e-3, refl)
        assert np.all(dyn >= 0.0) and np.all(dyn <= 1.0)
        assert all(np.all((d >= 0.0) & (d <= 1.0)) for d in dark.values())
        gain, _ = df.bend_contrast(cr, u, HT, t_nm, tx, ty, 3e-3, refl, borrmann=True)
        assert np.all(np.isfinite(gain)) and np.all(gain >= 0.0)
        np.testing.assert_allclose(dyn, np.minimum(gain, 1.0), rtol=1e-6, atol=1e-7)
    # At an exact zone axis many beams are strong together; BF still stays in [0, 1].
    u = df.orientation_from_zone(SI, (0, 1, 1))
    bf, _ = df.bend_contrast(SI, u, HT, np.linspace(1.0, 400.0, 50), 0.0, 0.0, 1e-3)
    assert np.all(bf >= 0.0) and np.all(bf <= 1.0) and bf.min() < 0.9


def test_reflections_inside_the_acceptance_do_not_darken_bright_field():
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    tx = np.linspace(theta_b - 0.01, theta_b + 0.01, 101)
    sym = {"bf_model": "symmetric"}
    wide, dark = df.bend_contrast(SI, u, HT, 60.0, tx, 0.0, 2.0 * theta_b + 1e-4, refl, **sym)
    np.testing.assert_array_equal(wide, 1.0)
    assert dark[(2, 2, 0)].max() > 0.5  # it still diffracts, into the aperture
    narrow, _ = df.bend_contrast(SI, u, HT, 60.0, tx, 0.0, 2.0 * theta_b - 1e-4, refl, **sym)
    assert narrow.min() < 0.5
    edge, _ = df.bend_contrast(SI, u, HT, 60.0, tx, 0.0, float(refl.two_theta_rad[0]), refl, **sym)
    assert edge.min() < 0.5  # a Bragg beam exactly at the acceptance edge counts as stopped
    # Dynamical: without absorption exactly 1 as well; with it only the anomalous absorption
    # of the pair (T_0 + T_g) shows, far weaker than the Bragg loss of the narrow acceptance.
    wide0, _ = df.bend_contrast(SI, u, HT, 60.0, tx, 0.0, 2.0 * theta_b + 1e-4, refl, 0.0)
    np.testing.assert_array_equal(wide0, 1.0)
    wide, dark = df.bend_contrast(SI, u, HT, 60.0, tx, 0.0, 2.0 * theta_b + 1e-4, refl)
    assert dark[(2, 2, 0)].max() > 0.5 and wide.min() > 0.8
    narrow, _ = df.bend_contrast(SI, u, HT, 60.0, tx, 0.0, 2.0 * theta_b - 1e-4, refl)
    assert narrow.min() < 0.1
    # Mixed set on [001]: at the 220 Bragg tilt, an acceptance between 2 theta(220) and
    # 2 theta(400) keeps BF near 1 although 220 takes most of the beam; a smaller one does not.
    u = df.orientation_from_zone(SI, (0, 0, 1))
    refl = cx.reflections_for(SI, [(2, 2, 0), (4, 0, 0)], HT)
    v = refl.g @ u.T
    tilt = 0.5 * float(refl.two_theta_rad[0]) * v[0, :2] / np.linalg.norm(v[0, :2])
    between = 0.5 * float(refl.two_theta_rad[0] + refl.two_theta_rad[1])
    bf, dark = df.bend_contrast(SI, u, HT, 40.0, tilt[0], tilt[1], between, refl, **sym)
    assert float(dark[(2, 2, 0)]) > 0.7
    assert float(bf) == pytest.approx(1.0 - float(dark[(4, 0, 0)]), abs=1e-6)
    assert float(bf) > 0.99
    below, _ = df.bend_contrast(SI, u, HT, 40.0, tilt[0], tilt[1], 5e-3, refl, **sym)
    assert float(below) < 0.3
    bf, dark = df.bend_contrast(SI, u, HT, 40.0, tilt[0], tilt[1], between, refl)
    assert float(dark[(2, 2, 0)]) > 0.7 and float(bf) > 0.99
    below, _ = df.bend_contrast(SI, u, HT, 40.0, tilt[0], tilt[1], 5e-3, refl)
    assert float(below) < 0.3


def test_bend_contrast_defaults_inputs_and_validation():
    u = df.orientation_from_zone(SI, (0, 0, 1))
    small = df.default_reflections(SI, HT, u, 0.02)
    # The in-zone {220} and {400} on [001]; {111} lies ~0.6 rad out of the zone.
    assert sorted(small.keys) == sorted(
        [
            (2, 2, 0),
            (2, -2, 0),
            (-2, 2, 0),
            (-2, -2, 0),
            (4, 0, 0),
            (-4, 0, 0),
            (0, 4, 0),
            (0, -4, 0),
        ]
    )
    assert len(df.default_reflections(SI, HT, u, 0.7)) > len(small)
    bf, dark = df.bend_contrast(SI, u, HT, 120.0, np.zeros((3, 4)), 0.01, 5e-3)
    assert bf.shape == (3, 4)
    assert set(dark) == set(df.default_reflections(SI, HT, u, 0.01, 5e-3).keys)
    scalar, _ = df.bend_contrast(SI, u, HT, 120.0, 0.004, 0.0, 5e-3)
    assert scalar.shape == ()
    other_ht = cx.low_order_reflections(SI, 200e3, 0.6)
    with pytest.raises(ValueError, match="200000"):
        df.bend_contrast(SI, u, HT, 120.0, 0.0, 0.0, 5e-3, other_ht)
    with pytest.raises(ValueError, match="stem_bend_factors"):
        df.bend_contrast(SI, u, HT, 120.0, 0.0, 0.0, 5e-3, mode="STEM")
    with pytest.raises(ValueError, match="bf_model"):
        df.bend_contrast(SI, u, HT, 120.0, 0.0, 0.0, 5e-3, bf_model="kinematic")
    with pytest.raises(ValueError):
        df.bend_contrast(SI, u, HT, 120.0, np.nan, 0.0, 5e-3)
    with pytest.raises(ValueError, match="NaN"):
        df.bend_contrast(SI, u, HT, np.array([np.nan, 50.0]), 0.0, 0.0, 5e-3)
    for bad in (np.nan, -1e-3):
        with pytest.raises(ValueError, match="acceptance"):
            df.bend_contrast(SI, u, HT, 120.0, 0.0, 0.0, bad)
    with pytest.raises(ValueError, match="'Au'"):
        df.bend_contrast(
            SI, u, HT, 120.0, 0.0, 0.0, 5e-3, cx.low_order_reflections(cx.crystal("Au"), HT, 0.6)
        )
    everything, _ = df.bend_contrast(SI, u, HT, 120.0, 0.004, 0.0, math.inf, bf_model="symmetric")
    assert float(everything) == 1.0  # an infinite acceptance passes every Bragg beam
    zero, _ = df.bend_contrast(SI, u, HT, 0.0, 0.003, 0.0, 5e-3)
    assert float(zero) == 1.0  # vacuum: nothing to diffract


def test_reachable_reflections_need_the_tilt_to_reach_bragg():
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    assert len(df.reachable_reflections(refl, u, 0.0)) == 1  # in zone: theta_B + margin
    tilted = df.tilt_matrix(theta_b + 0.1, 0.0) @ u  # 0.1 rad past Bragg
    assert len(df.reachable_reflections(refl, tilted, 0.05)) == 0
    assert len(df.reachable_reflections(refl, tilted, 0.11)) == 1


def test_reach_cut_measures_from_the_bragg_tilt():
    # 0.1 rad past Bragg needs a tilt of 0.1 rad back, not 0.1 + 2 theta_B nor 0.1 + theta_B.
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    tilted = df.tilt_matrix(theta_b + 0.1, 0.0) @ u
    assert len(df.reachable_reflections(refl, tilted, 0.1 * 1.0001, margin_w=1e-3)) == 1
    assert len(df.reachable_reflections(refl, tilted, 0.1 * 0.9999, margin_w=1e-3)) == 0
    before = df.tilt_matrix(theta_b - 0.004, 0.0) @ u  # 4 mrad short of Bragg
    assert len(df.reachable_reflections(refl, before, 0.0041, margin_w=1e-3)) == 1
    assert len(df.reachable_reflections(refl, before, 0.0039, margin_w=1e-3)) == 0


@pytest.mark.parametrize("acceptance", [0.012, 0.020, 0.030])
def test_default_set_shows_bend_contours_at_large_acceptances(acceptance):
    # A default set capped before the reach cut at |g| <= 0.75 1/A held no
    # reflection outside acceptances above ~10 mrad (Si, 300 kV), so bright field was exactly 1.
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.3)
    yy, xx = np.mgrid[0:96, 0:96] - 48
    tx = (5.2e-4 * xx).astype(np.float32)  # +-25 mrad across the field
    ty = (3.9e-4 * yy).astype(np.float32)
    refl = df.default_reflections(SI, HT, u, float(np.hypot(tx, ty).max()), acceptance)
    assert np.any(refl.two_theta_rad >= acceptance)
    assert len(refl) <= df.DEFAULT_MAX_REFLECTIONS + df.DEFAULT_MAX_INSIDE + 12  # whole groups
    bf, _ = df.bend_contrast(SI, u, HT, 120.0, tx, ty, acceptance)
    assert bf.min() < 0.5


def test_default_reflections_cap_by_extinction_distance_after_the_reach_cut():
    u = df.orientation_from_zone(SI, (0, 0, 1))
    four = df.default_reflections(SI, HT, u, 0.02, max_count=4)
    assert sorted(four.keys) == sorted([(2, 2, 0), (2, -2, 0), (-2, 2, 0), (-2, -2, 0)])
    assert len(df.default_reflections(SI, HT, u, 0.02, max_count=5)) == 4  # whole groups only
    assert len(df.default_reflections(SI, HT, u, 0.02, max_count=1)) == 4  # first group kept
    # Inside / outside: an acceptance between 2 theta(220) = 10.3 and 2 theta(400) = 14.5 mrad.
    split = df.default_reflections(SI, HT, u, 0.02, 0.012, max_inside=0)
    assert np.all(split.two_theta_rad >= 0.012) and (4, 0, 0) in split.keys
    assert (2, 2, 0) in df.default_reflections(SI, HT, u, 0.02, 0.012).keys
    assert df.default_g_max_inv_a(None, HT) == df.DEFAULT_G_MAX_INV_A
    edge = 2.0 * math.sin(0.015) / wavelength_a(HT)
    assert df.default_g_max_inv_a(0.03, HT) == pytest.approx(edge + df.DEFAULT_G_BAND_INV_A)
    with pytest.raises(ValueError):
        df.default_reflections(SI, HT, u, 0.02, max_count=-1)


def test_bend_contrast_can_skip_the_dark_field_maps_and_survives_infinite_thickness():
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.2)
    yy, xx = np.mgrid[0:48, 0:64]
    tx = (3e-4 * (xx - 32)).astype(np.float32)
    ty = (2e-4 * (yy - 24)).astype(np.float32)
    t_nm = np.full((48, 64), 150.0, np.float32)
    full, dark = df.bend_contrast(SI, u, HT, t_nm, tx, ty, 5e-3)
    lean, none = df.bend_contrast(SI, u, HT, t_nm, tx, ty, 5e-3, return_df=False)
    np.testing.assert_array_equal(full, lean)
    assert dark and none == {}
    t_nm[3, 5] = np.inf
    for model in ("dynamical", "symmetric"):
        bf, _ = df.bend_contrast(SI, u, HT, t_nm, tx, ty, 5e-3, bf_model=model)
        assert np.all(np.isfinite(bf)) and np.all((bf >= 0.0) & (bf <= 1.0))
    gain, _ = df.bend_contrast(SI, u, HT, t_nm, tx, ty, 5e-3, borrmann=True)
    assert np.all(np.isfinite(gain))


def test_the_anomalous_absorption_never_exceeds_the_mean_absorption():
    """U'_g <= U'_0: with a mean absorption mu_0 given, each reflection's ratio is capped at
    xi_g mu_0 / 2 pi; a mean large enough leaves A as it is."""
    u, refl = _g220_along_x()
    xi_nm = float(refl.xi_a[0]) / 10.0
    tx = np.linspace(-0.01, 0.01, 401).astype(np.float32)
    t_nm = 2.0 * xi_nm
    small_mu = 0.2 / xi_nm  # caps A at 0.2 / 2 pi = 0.032
    capped, _ = df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, 1.0, refl, 0.1, borrmann=True,
                                 mean_absorption_per_nm=small_mu)  # fmt: skip
    a_cap = xi_nm * small_mu / (2.0 * math.pi)
    same, _ = df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, 1.0, refl, a_cap, borrmann=True)
    np.testing.assert_allclose(capped, same, rtol=1e-5, atol=1e-6)
    free, _ = df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, 1.0, refl, 0.1, borrmann=True,
                               mean_absorption_per_nm=10.0 / xi_nm)  # fmt: skip
    plain, _ = df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, 1.0, refl, 0.1, borrmann=True)
    np.testing.assert_array_equal(free, plain)
    # the gain and the loss both shrink: the pair cannot absorb less than nothing
    assert capped.max() < plain.max() and capped.min() > plain.min()
    with pytest.raises(ValueError):
        df.bend_contrast(SI, u, HT, t_nm, tx, 0.0, 1.0, refl, anomalous_loss_bound=1.0)


def test_the_compounded_anomalous_loss_is_bounded():
    """Near a zone axis many reflections lose to anomalous absorption at once; with the
    bound N >= exp(-c mu_0 t) (the acceptance passing every Bragg beam, so B = 1 and the
    factor is N)."""
    u = df.orientation_from_zone(SI, (0, 0, 1), 0.3)
    yy, xx = np.mgrid[0:64, 0:64]
    tx = (4e-4 * (xx - 32)).astype(np.float32)
    ty = (4e-4 * (yy - 32)).astype(np.float32)
    t_nm, mu0, c = 300.0, 1.0 / 400.0, 1.0
    refl = df.default_reflections(SI, HT, u, 0.02, 1.0, max_inside=24)
    loose, _ = df.bend_contrast(SI, u, HT, t_nm, tx, ty, 1.0, refl, 0.1, borrmann=True,
                                mean_absorption_per_nm=mu0)  # fmt: skip
    held, _ = df.bend_contrast(SI, u, HT, t_nm, tx, ty, 1.0, refl, 0.1, borrmann=True,
                               mean_absorption_per_nm=mu0, anomalous_loss_bound=c)  # fmt: skip
    floor = math.exp(-c * mu0 * t_nm)
    assert float(loose.min()) < floor  # compounded without the bound
    assert float(held.min()) >= floor * (1.0 - 1e-5)
    np.testing.assert_array_equal(held[loose >= floor], loose[loose >= floor])


def test_bend_contrast_returns_only_the_dark_field_maps_asked_for():
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.2)
    yy, xx = np.mgrid[0:32, 0:48]
    tx = (3e-4 * (xx - 24)).astype(np.float32)
    ty = (2e-4 * (yy - 16)).astype(np.float32)
    refl = df.default_reflections(SI, HT, u, 0.02, 5e-3)
    bf, every = df.bend_contrast(SI, u, HT, 150.0, tx, ty, 5e-3, refl)
    bf2, some = df.bend_contrast(SI, u, HT, 150.0, tx, ty, 5e-3, refl, df_only=[2, 0])
    np.testing.assert_array_equal(bf, bf2)
    assert list(some) == [refl.keys[0], refl.keys[2]]
    for k, v in some.items():
        np.testing.assert_array_equal(v, every[k])
    with pytest.raises(ValueError):
        df.bend_contrast(SI, u, HT, 150.0, tx, ty, 5e-3, refl, df_only=[len(refl)])


def test_bend_contrast_is_deterministic():
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.2)
    yy, xx = np.mgrid[0:96, 0:128]
    tx = (2e-4 * (xx - 64)).astype(np.float32)
    ty = (1e-4 * (yy - 48)).astype(np.float32)
    a = df.bend_contrast(SI, u, HT, 150.0, tx, ty, 5e-3)
    b = df.bend_contrast(SI, u, HT, 150.0, tx, ty, 5e-3)
    np.testing.assert_array_equal(a[0], b[0])
    assert list(a[1]) == list(b[1])
    for k in a[1]:
        np.testing.assert_array_equal(a[1][k], b[1][k])


@pytest.mark.slow
def test_bend_contrast_speed_at_512_with_12_reflections():
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.3)
    refl = cx.low_order_reflections(SI, HT, 0.75, max_count=None).subset(np.arange(12))
    n = 512
    yy, xx = np.mgrid[0:n, 0:n] - n / 2
    tx = (2e-5 * xx + 1e-5 * yy).astype(np.float32)
    ty = (1.5e-5 * yy - 0.5e-5 * xx).astype(np.float32)
    t_nm = (80.0 + 60.0 * np.sin(xx / 90.0)).astype(np.float32)
    df.bend_contrast(SI, u, HT, t_nm, tx, ty, 5e-3, refl)
    clock = Clock()
    times = [clock.time(df.bend_contrast, SI, u, HT, t_nm, tx, ty, 5e-3, refl) for _ in range(5)]
    ms = 1e3 * float(np.median(times))
    clock.check(ms, 60.0, "bend_contrast 512^2, 12 reflections, median of 5")


# --------------------------------------------------------------------------- STEM


def test_stem_point_probe_reduces_to_the_parallel_beam_two_beam():
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])  # 2 theta_B = 10.25 mrad
    dets = (StemDetector("BF", 0.0, 4e-3), StemDetector("G", 8e-3, 12e-3))
    tx = np.linspace(theta_b - 0.008, theta_b + 0.008, 161)
    t_nm = np.array([[40.0], [150.0]])
    s = df.excitation_errors(refl, u, tx, 0.0, HT)[0].astype(np.float64)
    ref = df.two_beam(s, float(refl.xi_a[0]), 10.0 * t_nm)
    for alpha in (0.0, 1e-5):  # a point, and a disc far narrower than the rocking curve
        out = df.stem_bend_factors(SI, u, HT, t_nm, tx, 0.0, alpha, dets, reflections=refl)
        np.testing.assert_allclose(out["BF"], -ref, atol=5e-5)
        np.testing.assert_allclose(out["G"], ref, atol=5e-5)


@pytest.mark.parametrize("cl_scale", [1.0, 1.5])
def test_stem_disc_average_matches_brute_force_sampling(cl_scale):
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    alpha = 8e-3
    dets = (StemDetector("BF", 0.0, 5e-3), StemDetector("DF", 5e-3, 14e-3))
    offset = 1e-3
    tilts = theta_b + np.array([-6e-3, -2e-3, 0.0, 3e-3, 7e-3])
    t_nm = 90.0
    out = df.stem_bend_factors(
        SI,
        u,
        HT,
        t_nm,
        tilts,
        0.0,
        alpha,
        dets,
        cl_scale,
        reflections=refl,
        descan_offset_rad=offset,
    )
    # Brute force: a fine grid of incident directions in the disc, each with its own s.
    grid = np.linspace(-alpha, alpha, 601)
    kx, ky = np.meshgrid(grid, grid)
    inside = kx * kx + ky * ky <= alpha * alpha
    kx, ky = kx[inside], ky[inside]
    v = refl.g[0] @ u.T
    lam = wavelength_a(HT)
    s0 = df.excitation_errors(refl, u, tilts, 0.0, HT)[0].astype(np.float64)
    for i, tilt in enumerate(tilts):
        del tilt
        s = s0[i] - (kx * v[0] + ky * v[1])
        share = df.two_beam(s, float(refl.xi_a[0]), 10.0 * t_nm)
        for det in dets:

            def hit(px: np.ndarray, py: np.ndarray, det: StemDetector = det) -> np.ndarray:
                r = np.hypot(px, py) * cl_scale  # the rings shrink as 1 / cl_scale
                return ((r >= det.inner_rad) & (r < det.outer_rad)).astype(float)

            moved = hit(kx + offset + lam * v[0], ky + lam * v[1]) - hit(kx + offset, ky)
            ref = float(np.mean(share * moved))
            assert float(out[det.name][i]) == pytest.approx(ref, abs=3e-4)


def test_stem_detectors_that_cover_every_angle_see_no_net_change():
    dets = (
        StemDetector("a", 0.0, 4e-3),
        StemDetector("b", 4e-3, 15e-3),
        StemDetector("c", 15e-3, math.inf),
    )
    yy, xx = np.mgrid[0:40, 0:60]
    tx = 3e-4 * (xx - 30.0)
    ty = 2e-4 * (yy - 20.0)
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.2)
    out = df.stem_bend_factors(SI, u, HT, 140.0, tx, ty, 0.02, dets, descan_offset_rad=2e-3)
    np.testing.assert_allclose(out["a"] + out["b"] + out["c"], 0.0, atol=2e-6)
    u, refl = _g220_along_x()  # one reflection: no Friedel partner to cancel it
    out = df.stem_bend_factors(SI, u, HT, 140.0, 5e-3 + tx, ty, 0.02, dets, reflections=refl)
    np.testing.assert_allclose(out["a"] + out["b"] + out["c"], 0.0, atol=2e-6)
    assert np.abs(out["a"]).max() > 1e-3


def test_stem_at_survey_settings_leaves_haadf_alone_and_moves_bf_df_weakly():
    alpha = 0.030
    u, single = _g220_along_x()
    pair = cx.reflections_for(SI, [(2, 2, 0), (-2, -2, 0)], HT)
    theta_b = 0.5 * float(single.two_theta_rad[0])
    tx = np.linspace(-4.0 * theta_b, 4.0 * theta_b, 401)
    one = df.stem_bend_factors(
        SI, u, HT, 150.0, tx, 0.0, alpha, COLUMN_DETECTORS, reflections=single
    )
    two = df.stem_bend_factors(SI, u, HT, 150.0, tx, 0.0, alpha, COLUMN_DETECTORS, reflections=pair)
    np.testing.assert_array_equal(one["HAADF"], 0.0)
    for name in ("DF-S", "BF-S"):
        assert 1e-3 < np.abs(one[name]).max() < 0.05  # a few percent at most
        # A Friedel pair swaps electrons between its two Bragg chords: nearly no net change.
        assert np.abs(two[name]).max() < 0.05 * np.abs(one[name]).max()
    # With the default set over a bent field, K_d + delta_d stays a fraction.
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.2)
    yy, xx = np.mgrid[0:64, 0:64]
    out = df.stem_bend_factors(
        SI,
        u,
        HT,
        150.0,
        4e-4 * (xx - 32),
        3e-4 * (yy - 32),
        alpha,
        COLUMN_DETECTORS,
        descan_offset_rad=3e-3,
    )
    for det in COLUMN_DETECTORS:
        k_d = float(disc_annulus_fraction(3e-3, alpha, det.inner_rad, det.outer_rad))
        assert np.all(k_d + out[det.name] >= -1e-6) and np.all(k_d + out[det.name] <= 1 + 1e-6)
    np.testing.assert_array_equal(out["HAADF"], 0.0)


def test_stem_caps_the_total_bragg_loss_at_a_dense_zone_axis():
    # Au [001] on the zone at 60 nm: the eight in-zone {200}/{220} shares sum to ~2.5, so the
    # additive combination must be capped for the bright-field disc to stay a fraction.
    au = cx.crystal("Au")
    u = df.orientation_from_zone(au, (0, 0, 1))
    refl = df.default_reflections(au, HT, u, 1e-3)
    s = df.excitation_errors(refl, u, 0.0, 0.0, HT).astype(np.float64)
    assert float(np.sum(df.two_beam(s, refl.xi_a, 600.0))) > 2.0
    dets = (StemDetector("BF", 0.0, 2e-3), StemDetector("DF", 2e-3, 0.2))
    out = df.stem_bend_factors(au, u, HT, 60.0, 0.0, 0.0, 1e-4, dets, reflections=refl)
    assert float(out["BF"]) == pytest.approx(-1.0, abs=1e-5)  # the whole disc left, once
    assert float(out["DF"]) == pytest.approx(1.0, abs=1e-5)


def test_stem_rings_are_validated_like_the_disc_fractions():
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    backwards = (StemDetector("x", 0.05, 0.01),)  # outer < inner: an empty ring
    out = df.stem_bend_factors(SI, u, HT, 100.0, theta_b, 0.0, 0.01, backwards, reflections=refl)
    assert float(out["x"]) == 0.0
    assert float(disc_annulus_fraction(0.0, 0.01, 0.05, 0.01)) == 0.0
    with pytest.raises(ValueError, match="NaN"):
        df.stem_bend_factors(
            SI, u, HT, 100.0, 0.0, 0.0, 0.01, (StemDetector("n", math.nan, 0.01),), reflections=refl
        )
    with pytest.raises(ValueError, match="'Au'"):
        df.stem_bend_factors(
            cx.crystal("Au"), u, HT, 100.0, 0.0, 0.0, 0.01, backwards, reflections=refl
        )


@pytest.mark.parametrize("a_ratio", [0.0, 0.02, 0.1])
def test_stem_a_thick_pixel_does_not_change_the_thin_ones(a_ratio):
    # The table's thickness grid used to stretch to the thickest pixel, so a
    # 20 um pixel elsewhere moved a 100 nm pixel's BF-S delta by up to half its size (A = 0).
    u, refl = _g220_along_x()
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    dets = (StemDetector("BF", 0.0, 0.01), StemDetector("DF", 0.01, 0.05))

    def run(t_nm: object) -> dict[str, np.ndarray]:
        return df.stem_bend_factors(
            SI, u, HT, t_nm, theta_b, 0.0, 0.01, dets, reflections=refl, absorption_ratio=a_ratio
        )

    alone = run(np.array([100.0]))
    for thick in (2e3, 2e4, 2e5, np.inf):
        both = run(np.array([thick, 100.0]))
        for name in ("BF", "DF"):
            # A thicker pixel may only refine the s grid (never coarsen it): agreement to the
            # table's interpolation error, where the old grid erred by up to 3e-2.
            assert float(both[name][1]) == pytest.approx(float(alone[name][0]), abs=1e-4)
            assert math.isfinite(float(both[name][0])) and abs(float(both[name][0])) < 1.0
    if a_ratio == 0.0:
        # Beyond ~16 xi the table holds the fringe average of its last 8 xi: a 20 um pixel sees
        # the mean response over that window, not one arbitrary fringe phase.
        xi_nm = float(refl.xi_a[0]) / 10.0
        window = run(np.linspace(8.0, 16.0, 257) * xi_nm)
        assert float(run(2e4)["BF"]) == pytest.approx(float(np.mean(window["BF"])), abs=2e-3)


def test_stem_is_insensitive_to_the_direction_count_and_deterministic():
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.2)
    yy, xx = np.mgrid[0:32, 0:48]
    tx, ty = 5e-4 * (xx - 24), 4e-4 * (yy - 16)
    # The chord count is raised automatically until the chords resolve the s grid, so even
    # K = 1 agrees with K = 4096 to well below detector noise (1e-4 of the beam).
    a = df.stem_bend_factors(SI, u, HT, 120.0, tx, ty, 0.02, COLUMN_DETECTORS, n_directions=1)
    b = df.stem_bend_factors(SI, u, HT, 120.0, tx, ty, 0.02, COLUMN_DETECTORS, n_directions=4096)
    c = df.stem_bend_factors(SI, u, HT, 120.0, tx, ty, 0.02, COLUMN_DETECTORS, n_directions=1)
    for name in a:
        np.testing.assert_allclose(a[name], b[name], atol=1e-4)
        np.testing.assert_array_equal(a[name], c[name])
        assert a[name].dtype == np.float32 and a[name].shape == (32, 48)
    with pytest.raises(ValueError):
        df.stem_bend_factors(SI, u, HT, 120.0, tx, ty, -0.01, COLUMN_DETECTORS)
    with pytest.raises(ValueError):
        df.stem_bend_factors(SI, u, HT, 120.0, tx, ty, 0.02, COLUMN_DETECTORS, cl_scale=0.0)


@pytest.mark.slow
def test_stem_bend_factors_speed_at_512_with_12_reflections():
    u = df.orientation_from_zone(SI, (0, 1, 1), 0.3)
    refl = cx.low_order_reflections(SI, HT, 0.75, max_count=None).subset(np.arange(12))
    n = 512
    yy, xx = np.mgrid[0:n, 0:n] - n / 2
    tx = (2e-5 * xx + 1e-5 * yy).astype(np.float32)
    ty = (1.5e-5 * yy - 0.5e-5 * xx).astype(np.float32)
    t_nm = (80.0 + 60.0 * np.sin(xx / 90.0)).astype(np.float32)
    df.stem_bend_factors(SI, u, HT, t_nm, tx, ty, 0.03, COLUMN_DETECTORS, reflections=refl)
    clock = Clock()
    times = [
        clock.time(df.stem_bend_factors, SI, u, HT, t_nm, tx, ty, 0.03, COLUMN_DETECTORS,
                   reflections=refl)
        for _ in range(3)
    ]  # fmt: skip
    ms = 1e3 * float(np.median(times))
    clock.check(ms, 100.0, "stem_bend_factors 512^2, 12 reflections, median of 3")
