"""The Kikuchi table (``wave/kikuchi.py``): that the shipped one is what the code computes, that
its bands are where the lattice puts them, and that a lookup behaves at its edges."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_optics.wave import bloch, kikuchi
from autoacem_optics.wave.lobato import scattering_factor
from autoacem_optics.wave.units import wavelength_a

A = 3.905
LAM = wavelength_a(300e3)


@pytest.fixture(scope="module")
def master() -> kikuchi.Master:
    return kikuchi.load()


def test_the_shipped_table_says_what_it_is_of(master) -> None:
    about = master.about
    assert about["ht_v"] == 300e3 and about["abc_a"] == [A, A, A]
    assert sorted(site[0] for site in about["sites"]) == [8, 8, 8, 22, 38]
    assert kikuchi.cell_of(master) == bloch.srtio3()
    assert math.degrees(math.atan(master.extent)) > 25.0
    assert math.degrees(math.atan(master.step)) == pytest.approx(0.05, rel=1e-6)
    # A thicker crystal keeps less of what it channels.
    assert list(master.mean) == sorted(master.mean, reverse=True)
    assert 0.5 < master.mean[-1] < master.mean[0] < 1.0


def test_the_shipped_table_is_what_the_code_computes(master) -> None:
    about = master.about
    pot = bloch.potential(kikuchi.cell_of(master), about["ht_v"], about["g_max"])
    rng = np.random.default_rng(11)
    n = master.pattern.shape[-1]
    ix, iy = rng.integers(0, n, 24), rng.integers(0, n, 24)
    over = about["oversample"]
    offsets = (np.arange(over) + 0.5) / over - 0.5
    fresh = np.zeros((24, len(master.thickness_a)))
    for oy in offsets:
        for ox in offsets:
            h = master.half
            d = kikuchi.directions_of((ix - h + ox) * master.step, (iy - h + oy) * master.step)
            waves = bloch.solve(pot, d, about["n_beams"])
            fresh += bloch.channelling(pot, waves, master.thickness_a) / over**2
    assert master.pattern[:, iy, ix].T == pytest.approx(fresh, abs=2e-3)


def _across(master, turn_deg: float, along: float, thickness_a: float = 1000.0):
    """The pattern on a line across the band that runs out from the pole at ``turn_deg``."""
    t = math.radians(turn_deg)
    d = np.linspace(-0.015, 0.015, 601)
    x = along * math.cos(t) - d * math.sin(t)
    y = along * math.sin(t) + d * math.cos(t)
    return d, master.sample(x, y, thickness_a)


def _sides(d: np.ndarray, profile: np.ndarray) -> tuple[float, float]:
    """A band's two sides: where it is halfway between its top and the troughs beside it."""
    half = (profile.max() + profile.min()) / 2.0
    above = d[profile > half]
    return float(above.min()), float(above.max())


@pytest.mark.parametrize(
    ("turn_deg", "g", "what"),
    [
        (45.0, math.sqrt(2.0) / A, "the {110} band, edged by 110"),
        (0.0, 2.0 / A, "the {100} band, edged by 200: 100 is nearly absent in SrTiO3"),
    ],
)
def test_a_band_is_as_wide_as_twice_its_bragg_angle(master, turn_deg, g, what) -> None:
    bragg = LAM * g / 2.0
    for along in (0.12, 0.2):
        d, profile = _across(master, turn_deg, along)
        near = np.abs(d) < 2.0 * bragg  # the band and the dark line on each side of it
        low, high = _sides(d[near], profile[near])
        width = 2.0 * bragg * math.sqrt(1.0 + along**2)  # the gnomonic stretch off the pole
        assert high - low == pytest.approx(width, rel=0.15), what
        assert (low + high) / 2.0 == pytest.approx(0.0, abs=0.1 * width), what
        inside = profile[np.abs(d) < 0.7 * bragg].mean()
        outside = profile[(np.abs(d) > 1.5 * bragg) & (np.abs(d) < 2.5 * bragg)].mean()
        assert inside > outside + 0.3, what


def test_the_pattern_has_the_zone_s_symmetry(master) -> None:
    rng = np.random.default_rng(5)
    x, y = rng.uniform(0.0, 0.4, 200), rng.uniform(0.0, 0.4, 200)
    here = master.sample(x, y, 800.0)
    for other in ((-x, y), (x, -y), (y, x), (-y, -x)):
        assert master.sample(*other, 800.0) == pytest.approx(here, abs=1e-6)


def test_the_bands_come_in_with_thickness_and_ride_about_one(master) -> None:
    rng = np.random.default_rng(6)
    x, y = rng.uniform(-0.4, 0.4, 4000), rng.uniform(-0.4, 0.4, 4000)
    assert master.sample(x, y, 0.0) == pytest.approx(1.0)
    contrast = [float(master.sample(x, y, t).std()) for t in (50.0, 150.0, 300.0, 1000.0)]
    assert contrast[0] < contrast[1] < contrast[2] and contrast[3] > 0.08
    for t in (300.0, 1000.0, 2200.0, 5000.0):
        assert float(master.sample(x, y, t).mean()) == pytest.approx(1.0, abs=0.03)
    # Past the last table the pattern stays as the last has it.
    assert master.sample(x, y, 5000.0) == pytest.approx(master.sample(x, y, 2200.0))


def test_past_the_patch_there_are_no_bands(master) -> None:
    far = master.extent * 1.2
    assert master.sample(np.array([far, 0.1, -far]), np.array([0.1, far, far]), 1000.0) == pytest.approx(1.0)


def test_relative_is_against_the_average_direction(master) -> None:
    rng = np.random.default_rng(7)
    x, y = rng.uniform(-0.45, 0.45, 20000), rng.uniform(-0.45, 0.45, 20000)
    assert float(master.sample(x, y, 1000.0, relative=True).mean()) == pytest.approx(1.0, abs=0.02)
    # Down the zone itself the atoms see more of the beam than on average.
    assert float(master.sample(np.zeros(1), np.zeros(1), 600.0, relative=True)[0]) > 1.2


def test_a_small_table_round_trips_through_a_file(tmp_path) -> None:
    small = kikuchi.compute(
        bloch.srtio3(), 300e3, thickness_a=np.array([400.0, 900.0]), extent=0.02,
        step=0.002, n_beams=24, g_max=1.0, oversample=1, workers=1,
    )  # fmt: skip
    kikuchi.save(small, tmp_path / "small.npz")
    back = kikuchi.read(tmp_path / "small.npz")
    assert back.pattern == pytest.approx(small.pattern, abs=2e-3)
    assert back.about == small.about and back.step == small.step
    assert np.array_equal(back.pattern, np.transpose(back.pattern, (0, 2, 1)))


def test_the_diffuse_halo_is_the_vibrating_atom_s_cross_section() -> None:
    theta = np.array([0.06, 0.1, 0.2])
    q2 = (theta / LAM) ** 2
    rel = bloch.relativistic_gamma(300e3)
    one = kikuchi.diffuse_per_a([(38, 0.01, 0.62)], 300e3, theta, 1e-6)
    by_hand = rel**2 * 0.01 * scattering_factor(38, q2) ** 2 * (1.0 - np.exp(-0.62 * q2 / 2.0))
    assert one == pytest.approx(by_hand, rel=1e-3)
    # A glass scatters all of it diffusely, a crystal only as far as its atoms move.
    glass = kikuchi.diffuse_per_a([(38, 0.01, None)], 300e3, theta, 1e-6)
    assert np.all(glass > one) and glass[2] == pytest.approx(one[2], rel=0.01)
    # It falls steeply with angle, and twice the atoms scatter twice as much.
    assert one[0] > 5 * one[1] > 25 * one[2]
    assert kikuchi.diffuse_per_a([(38, 0.02, 0.62)], 300e3, theta, 1e-6) == pytest.approx(2 * one)
    # A wide cone smears it: more just outside the cone than a pencil beam would put there.
    cone = kikuchi.diffuse_per_a([(38, 0.01, 0.62)], 300e3, theta, 0.033)
    assert cone[0] > one[0] and cone[2] == pytest.approx(one[2], rel=0.15)
