"""Probe beams inside the aperture and the coefficients that make a probe."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics import Aberrations
from autoacem_optics.wave import units
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.probe import (
    beam_indices,
    probe_coefficients,
    probe_wave,
    split_tilt,
)


def test_beam_count_follows_pi_alpha_l_over_lambda_squared() -> None:
    grid = Grid(nx=200, ny=200, lx_a=20.0, ly_a=20.0)
    beams = beam_indices(grid, 80e3, 0.030)
    lam = units.wavelength_a(80e3)
    predicted = np.pi * (0.030 * 20.0 / lam) ** 2
    assert beams.count == pytest.approx(predicted, rel=0.05)
    assert np.all(lam * np.hypot(beams.gx_inv_a, beams.gy_inv_a) <= 0.030 + 1e-12)
    quarter = beam_indices(grid, 80e3, 0.030, interpolation=2)
    assert quarter.count == pytest.approx(beams.count / 4.0, rel=0.1)
    assert np.all(quarter.m % 2 == 0) and np.all(quarter.n % 2 == 0)


def test_beam_indices_refuse_an_aperture_outside_the_band() -> None:
    grid = Grid(nx=16, ny=16, lx_a=16.0, ly_a=16.0)  # dx = 1 A: theta_max ~ 14 mrad at 80 kV
    with pytest.raises(ValueError, match="band"):
        beam_indices(grid, 80e3, 0.030)


def test_beam_indices_refuse_an_interpolation_that_does_not_divide_the_grid() -> None:
    grid = Grid(nx=64, ny=64, lx_a=12.8, ly_a=12.8)
    with pytest.raises(ValueError, match="does not divide"):
        beam_indices(grid, 80e3, 0.030, interpolation=3)  # a 21.33-pixel window is not a window


def test_probe_wave_is_normalised_centred_and_airy_sized() -> None:
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    psi = probe_wave(grid, 80e3, 0.030, Aberrations(), (12.8, 12.8))
    assert psi.dtype == np.complex64
    p = np.abs(psi) ** 2
    assert float(p.sum()) == pytest.approx(1.0, rel=1e-5)
    iy, ix = np.unravel_index(int(np.argmax(p)), p.shape)
    assert (ix, iy) == (128, 128)
    # Airy first zero at 0.61 lambda / alpha ~ 0.85 A: half the intensity inside ~0.5 A.
    x = (np.arange(256) - 128) * grid.dx_a
    r = np.hypot(x[None, :], x[:, None])
    inside = p[r <= 0.5].sum()
    assert 0.4 < inside < 0.75


def test_coefficients_encode_position_as_a_phase_ramp_and_normalise_to_the_window() -> None:
    grid = Grid(nx=64, ny=64, lx_a=12.8, ly_a=12.8)
    beams = beam_indices(grid, 80e3, 0.030)
    positions = np.array([[0.0, 0.0], [3.2, 0.0]])
    c = probe_coefficients(beams, 80e3, Aberrations(), positions, window_pixels=grid.pixels)
    assert c.shape == (2, beams.count) and c.dtype == np.complex64
    ratio = c[1] / c[0]
    assert np.allclose(
        np.angle(ratio), np.angle(np.exp(-2j * np.pi * beams.gx_inv_a * 3.2)), atol=1e-5
    )
    # Reconstruct the vacuum wave from the coefficients and check unit intensity.
    x = np.arange(grid.nx) * grid.dx_a
    y = np.arange(grid.ny) * grid.dy_a
    phase = np.exp(
        2j
        * np.pi
        * (
            beams.gx_inv_a[:, None, None] * x[None, None, :]
            + beams.gy_inv_a[:, None, None] * y[None, :, None]
        )
    )
    psi = np.tensordot(c[0], phase, axes=(0, 0))
    assert float((np.abs(psi) ** 2).sum()) == pytest.approx(1.0, rel=1e-4)
    # And it peaks at the position (the origin pixel).
    assert np.unravel_index(int(np.argmax(np.abs(psi))), psi.shape) == (0, 0)


def test_defocus_broadens_the_probe_symmetrically_in_sign() -> None:
    grid = Grid(nx=192, ny=192, lx_a=19.2, ly_a=19.2)
    sharp = np.abs(probe_wave(grid, 80e3, 0.030, Aberrations(), (9.6, 9.6))) ** 2
    over = np.abs(probe_wave(grid, 80e3, 0.030, Aberrations(c1_m=5e-9), (9.6, 9.6))) ** 2
    under = np.abs(probe_wave(grid, 80e3, 0.030, Aberrations(c1_m=-5e-9), (9.6, 9.6))) ** 2
    assert sharp.max() > 1.5 * over.max()
    assert over.max() == pytest.approx(under.max(), rel=1e-3)  # pure defocus is sign-symmetric


def test_beam_tilt_displaces_the_probe_by_c1_times_tau() -> None:
    """Aperture selected untilted, chi evaluated at omega + tau (aberrations.py)."""
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    ab = Aberrations(c1_m=5e-9)
    straight = np.abs(probe_wave(grid, 80e3, 0.030, ab, (12.8, 12.8))) ** 2
    tilted = np.abs(probe_wave(grid, 80e3, 0.030, ab, (12.8, 12.8), tilt_rad=(0.010, 0.0))) ** 2
    iy0, ix0 = np.unravel_index(int(np.argmax(straight)), straight.shape)
    iy1, ix1 = np.unravel_index(int(np.argmax(tilted)), tilted.shape)
    # C1 * tau = 5e-9 m * 0.010 = 0.5 A = 5 pixels along +x, none along y.
    assert (ix1 - ix0, iy1 - iy0) == (round(0.5 / grid.dx_a), 0)
    assert float(tilted.sum()) == pytest.approx(1.0, rel=1e-5)
    # The aperture is selected untilted: the tilt changes phases, not membership.
    beams = beam_indices(grid, 80e3, 0.030)
    centre = np.zeros((1, 2))
    flat = probe_coefficients(beams, 80e3, ab, centre, window_pixels=grid.pixels)
    leaning = probe_coefficients(
        beams, 80e3, ab, centre, tilt_rad=(0.010, 0.0), window_pixels=grid.pixels
    )
    assert np.allclose(np.abs(flat), np.abs(leaning), atol=1e-7)
    assert not np.allclose(np.angle(flat), np.angle(leaning))


def test_coefficients_refuse_a_bad_position_array_and_an_empty_window() -> None:
    grid = Grid(nx=64, ny=64, lx_a=12.8, ly_a=12.8)
    beams = beam_indices(grid, 80e3, 0.030)
    transposed = np.array([[0.0, 3.2, 6.4], [0.0, 0.0, 0.0]])  # (2, P), not (P, 2)
    with pytest.raises(ValueError, match=r"\(P, 2\)"):
        probe_coefficients(beams, 80e3, Aberrations(), transposed, window_pixels=grid.pixels)
    with pytest.raises(ValueError, match="window_pixels"):
        probe_coefficients(beams, 80e3, Aberrations(), np.zeros((1, 2)), window_pixels=0)


def test_at_zero_headroom_a_tilt_stays_in_chi_and_the_beams_say_so() -> None:
    """Today's physics, and the data structure admits it rather than implying
    the disc moved: tilt_rad is where the APERTURE went, and it went nowhere."""
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    beams = beam_indices(grid, 80e3, 0.030)
    assert beams.lit is None and beams.lit_count == beams.count
    assert beams.headroom_rad == 0.0
    leaning = beams.at_tilt((0.015, -0.005))
    assert leaning.tilt_rad == (0.0, 0.0)          # the aperture cannot move
    assert leaning.tilt_residual_rad == (0.015, -0.005)  # so chi carries all of it
    assert leaning.lit is None
    assert leaning.count == beams.count
    assert beams.at_tilt((0.0, 0.0)) is beams      # a no-op is the same object


def test_the_tilt_quantum_is_lambda_f_over_l() -> None:
    """The tilt quantum is 6.6 mrad at the shipped f = 4 on a 25.28 A cell,
    and it scales exactly with f."""
    lam = units.wavelength_a(80e3)
    for f in (1, 2, 4):
        grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=12.8)
        beams = beam_indices(grid, 80e3, 0.030, f)
        assert beams.tilt_quantum_rad == pytest.approx((lam * f / 25.6, lam * f / 12.8))
    assert units.wavelength_a(80e3) * 4 / 25.28 == pytest.approx(6.607e-3, rel=1e-3)


def test_headroom_widens_the_set_and_a_quantised_tilt_lights_exactly_as_many() -> None:
    """A quantised tilt is a RIGID TRANSLATION of the selection on its own
    sublattice, so the lit count cannot change. Measured over 333 tilts on
    three fixtures: it never does."""
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    plain = beam_indices(grid, 80e3, 0.030)
    wide = beam_indices(grid, 80e3, 0.030, headroom_rad=0.015)
    assert wide.count > 2.0 * plain.count      # the band grew by ~1.6x in radius
    # A wide set is masked even untilted: it HOLDS more beams than the aperture
    # LIGHTS, which is the whole trick that lets one S-matrix serve many tilts.
    assert wide.lit_count == plain.count
    assert wide.lit is not None and wide.lit_count < wide.count
    quantum = wide.tilt_quantum_rad[0]
    for magnitude in (quantum, 3 * quantum, 0.015):
        for direction in ((1.0, 0.0), (0.0, -1.0), (0.6, 0.8)):
            tilted = wide.at_tilt((magnitude * direction[0], magnitude * direction[1]))
            assert tilted.count == wide.count           # the SET does not change
            assert tilted.lit_count == plain.count      # the LIT DISC does not either
            assert abs(tilted.tilt_rad[0] - magnitude * direction[0]) <= quantum / 2 + 1e-15


def test_a_tilt_past_the_headroom_is_refused_by_the_field_that_would_fix_it() -> None:
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    wide = beam_indices(grid, 80e3, 0.030, headroom_rad=0.010)
    with pytest.raises(ValueError, match="beam_tilt_headroom_rad"):
        wide.at_tilt((0.012, 0.0))
    wide.at_tilt((0.010, 0.0))  # exactly the headroom is inside it


def test_split_tilt_is_the_rule_on_its_own() -> None:
    """A frame's record and a refusal need the numbers, not a beam set: one
    rule, one function, no meshgrid."""
    quantum = (0.004, 0.005)
    assert split_tilt((0.011, -0.002), quantum, 0.0) == ((0.0, 0.0), (0.011, -0.002))
    aperture, residual = split_tilt((0.011, -0.002), quantum, 0.020)
    assert aperture == pytest.approx((0.012, 0.0))
    assert residual == pytest.approx((-0.001, -0.002))
    assert abs(residual[0]) <= quantum[0] / 2 + 1e-15
    assert abs(residual[1]) <= quantum[1] / 2 + 1e-15
    with pytest.raises(ValueError, match="beam_tilt_headroom_rad"):
        split_tilt((0.021, 0.0), quantum, 0.020)
    # A set that claims headroom but has lost its quantum would otherwise
    # answer 'the aperture cannot move' for every tilt inside that headroom.
    with pytest.raises(ValueError, match="tilt_quantum_rad"):
        split_tilt((0.011, -0.002), (0.0, 0.0), 0.020)


def test_a_moved_aperture_normalises_by_the_beams_it_actually_lights() -> None:
    """The probe stays unit intensity when the disc moves; if the norm used the
    whole SET instead of the lit disc, this would read (lit/set) of the beam."""
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    wide = beam_indices(grid, 80e3, 0.030, headroom_rad=0.015)
    tilted = wide.at_tilt((wide.tilt_quantum_rad[0] * 2, 0.0))
    coefficients = probe_coefficients(
        tilted, 80e3, Aberrations(), np.zeros((1, 2)), window_pixels=grid.pixels
    )
    assert float((np.abs(coefficients) ** 2).sum() * grid.pixels) == pytest.approx(1.0, rel=1e-5)
    unlit = ~np.asarray(tilted.lit)
    assert np.all(coefficients[0][unlit] == 0.0)  # a beam outside the disc carries nothing


def test_a_moved_aperture_puts_a_plane_wave_ramp_on_the_probe_and_nothing_else() -> None:
    """The physical content of a quantised tilt: the probe's INTENSITY is what
    it always was (that is why C1*tau still holds) and the wave differs by the
    lattice phase exp(2 pi i g_tau . r) that moves the far field."""
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    ab = Aberrations(c1_m=5e-9)
    quantum = units.wavelength_a(80e3) / 25.6  # 1.6311 mrad here
    # The probe sits at the origin so the ramp carries no constant phase of its
    # own (it would be exp(-2 pi i g_tau . r0) anywhere else).
    straight = probe_wave(grid, 80e3, 0.030, ab, (0.0, 0.0), tilt_rad=(quantum, 0.0))
    moved = probe_wave(
        grid, 80e3, 0.030, ab, (0.0, 0.0), tilt_rad=(quantum, 0.0), headroom_rad=0.010
    )
    peak = float(np.abs(straight).max())
    # measured 3.4e-7 and 1.1e-7 of peak: complex64 through two different index
    # placements and one ifft2. 1e-5 is ~30x margin.
    assert np.abs(np.abs(moved) ** 2 - np.abs(straight) ** 2).max() < 1e-5 * peak**2
    x = (np.arange(grid.nx) * grid.dx_a)[None, :]
    ramp = np.exp(2j * np.pi * x / 25.6)  # exactly one reciprocal-lattice step in x
    assert np.abs(moved - straight * ramp).max() < 1e-5 * peak
    assert float((np.abs(moved) ** 2).sum()) == pytest.approx(1.0, rel=1e-5)


def test_the_lit_count_holds_over_a_sweep_of_tilts_on_three_fixtures() -> None:
    """The invariant the whole scheme rests on, swept rather than sampled: 333
    tilts (37 directions x 3 magnitudes x 3 fixtures, square and rectangular
    cells, f = 1 and f = 2) and the lit count is the untilted count every time.

    It holds because the set is built with half a quantum's DIAGONAL of slack
    beyond the headroom, so the rigid translation of the lit disc never runs
    off the edge of the stored set.
    """
    fixtures = (  # (grid, interpolation, aperture_rad, headroom_rad)
        (Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6), 1, 0.030, 0.015),
        (Grid(nx=256, ny=128, lx_a=25.6, ly_a=12.8), 1, 0.020, 0.008),
        (Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6), 2, 0.030, 0.020),
    )
    checked = 0
    for grid, f, alpha, headroom in fixtures:
        plain = beam_indices(grid, 80e3, alpha, f)
        wide = beam_indices(grid, 80e3, alpha, f, headroom_rad=headroom)
        assert wide.count > plain.count
        qx, qy = wide.tilt_quantum_rad
        for angle in np.linspace(0.0, 2.0 * np.pi, 37, endpoint=False):
            for fraction in (0.25, 0.6, 1.0):
                tilt = (
                    headroom * fraction * float(np.cos(angle)),
                    headroom * fraction * float(np.sin(angle)),
                )
                tilted = wide.at_tilt(tilt)
                assert tilted.count == wide.count
                assert tilted.lit_count == plain.count
                assert abs(tilted.tilt_residual_rad[0]) <= qx / 2 + 1e-15
                assert abs(tilted.tilt_residual_rad[1]) <= qy / 2 + 1e-15
                checked += 1
    assert checked == 333


def test_a_moved_aperture_moves_the_far_field_to_the_quantised_tilt() -> None:
    """What a moved disc is FOR: the diffraction pattern's centre of mass sits
    on tau_q, which is what a phase-only tilt cannot do.

    The lit set is a rigid translate of a set symmetric under g -> -g, so the
    centroid is tau_q exactly; measured worst deviation over these five tilts
    is 6.8e-10 rad (complex64 through one fft2), and the 1e-4 rad asserted here
    is a floor far under the 1.63 mrad quantum this fixture rounds to.
    """
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    lam = units.wavelength_a(80e3)
    quantum = (lam / grid.lx_a, lam / grid.ly_a)
    theta_x = lam * np.fft.fftfreq(grid.nx, d=grid.dx_a)
    theta_y = lam * np.fft.fftfreq(grid.ny, d=grid.dy_a)
    for tilt in ((0.0, 0.0), (0.008, 0.0), (0.0, -0.010), (0.006, 0.008), (-0.012, 0.004)):
        psi = probe_wave(
            grid,
            80e3,
            0.030,
            Aberrations(c1_m=5e-9),
            (12.8, 12.8),
            tilt_rad=tilt,
            headroom_rad=0.015,
        )
        far = np.abs(np.asarray(np.fft.fft2(psi))) ** 2
        weight = float(far.sum())
        centre_of_mass = (
            float((far * theta_x[None, :]).sum()) / weight,
            float((far * theta_y[:, None]).sum()) / weight,
        )
        quantised, _ = split_tilt(tilt, quantum, 0.015, aperture_rad=0.030)
        assert centre_of_mass == pytest.approx(quantised, abs=1e-4)
