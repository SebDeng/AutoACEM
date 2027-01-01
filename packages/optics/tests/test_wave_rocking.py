"""The transmission table (``wave/rocking.py``): that the shipped one is what the code computes,
and that a crystal goes dark where its planes diffract."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_optics.wave import bloch, rocking
from autoacem_optics.wave.kikuchi import directions_of
from autoacem_optics.wave.units import wavelength_a

A = 3.905
LAM = wavelength_a(300e3)


@pytest.fixture(scope="module")
def table() -> rocking.Rocking:
    return rocking.load()


def test_the_shipped_table_says_what_it_is_of(table) -> None:
    assert table.about["ht_v"] == 300e3 and table.about["abc_a"] == [A, A, A]
    assert list(table.thickness_a) == [200.0 * k for k in range(1, 11)]
    assert list(table.aperture_rad[:3]) == [3e-3, 8e-3, 16e-3] and np.isinf(table.aperture_rad[3])
    # A wider aperture passes more, a thicker crystal less.
    assert np.all(np.diff(table.mean, axis=0) > 0.0) and np.all(np.diff(table.mean, axis=1) < 0.0)
    assert 0.3 < table.mean[0, 4] < table.mean[3, 4] < 0.9


def test_the_shipped_table_is_what_the_code_computes(table) -> None:
    about = table.about
    pot = bloch.potential(bloch.srtio3(), about["ht_v"], about["g_max"])
    rng = np.random.default_rng(12)
    n = table.table.shape[-1]
    ix, iy = rng.integers(0, n, 16), rng.integers(0, n, 16)
    over = about["oversample"]
    offsets = (np.arange(over) + 0.5) / over - 0.5
    fresh = np.zeros((16,))
    for oy in offsets:
        for ox in offsets:
            h = table.half
            d = directions_of((ix - h + ox) * table.step, (iy - h + oy) * table.step)
            waves = bloch.solve(pot, d, about["n_beams"])
            fresh += np.abs(bloch.beams(waves, 1000.0)[:, 0]) ** 2 / over**2
    # The narrowest aperture is the direct beam alone; a value is kept to one part in 255.
    assert table.table[0, 4, iy, ix] == pytest.approx(fresh, abs=4e-3)


def test_the_apertures_take_in_beams_at_their_own_angles(table) -> None:
    assert [table.channel(a) for a in (1e-3, 3e-3, 4e-3, 7.9e-3, 8e-3, 12e-3, 20e-3, 1.0)] == [
        0, 0, 0, 0, 1, 1, 2, 2,
    ]  # fmt: skip
    assert table.channel(math.inf) == 3


def test_the_direct_beam_is_dark_where_a_plane_diffracts(table) -> None:
    # Across the {110} planes' trace, 0.2 out from the zone, in a crystal half an extinction
    # distance thick (xi_110 is 79 nm): the direct beam has gone over to the diffracted one at
    # the Bragg angle on each side, and is there between and well outside.
    bragg = LAM * math.sqrt(2.0) / A / 2.0
    d = np.linspace(-4.0 * bragg, 4.0 * bragg, 161)
    t = math.radians(45.0)
    x, y = 0.2 * math.cos(t) - d * math.sin(t), 0.2 * math.sin(t) + d * math.cos(t)
    profile = table.sample(x, y, 400.0, 3e-3)
    for side in (d < 0, d > 0):
        darkest = abs(float(d[side][np.argmin(profile[side])]))
        assert darkest == pytest.approx(bragg, rel=0.3)
    far = profile[np.abs(d) > 3.0 * bragg].mean()
    assert profile.min() < 0.6 * far


def test_a_lookup_is_about_one_and_one_where_there_is_no_crystal(table) -> None:
    rng = np.random.default_rng(8)
    x, y = rng.uniform(-0.4, 0.4, 20000), rng.uniform(-0.4, 0.4, 20000)
    for aperture in (3e-3, 8e-3, math.inf):
        here = table.sample(x, y, 1000.0, aperture)
        assert float(here.mean()) == pytest.approx(1.0, abs=0.03)
    assert table.sample(x, y, 0.0, 3e-3) == pytest.approx(1.0)
    far = table.step * table.table.shape[-1] * 1.1
    assert table.sample(np.array([far]), np.array([0.0]), 1000.0, 3e-3) == pytest.approx(1.0)
    # The contours are the direct beam's: with everything let through, only absorption turns.
    assert table.sample(x, y, 1000.0, 3e-3).std() > 3.0 * table.sample(x, y, 1000.0, math.inf).std()
    # Thickness may differ from point to point.
    mixed = table.sample(x[:4], y[:4], np.array([0.0, 500.0, 1000.0, 5000.0]), 3e-3)
    assert mixed[0] == 1.0 and mixed[2] == pytest.approx(float(table.sample(x[2:3], y[2:3], 1000.0, 3e-3)[0]))


def test_a_small_table_round_trips_through_a_file(tmp_path) -> None:
    small = rocking.compute(
        bloch.srtio3(), 300e3, thickness_a=np.array([400.0, 800.0]), aperture_rad=np.array([3e-3, np.inf]),
        extent=0.02, step=0.004, n_beams=24, g_max=1.0, oversample=1, workers=1,
    )  # fmt: skip
    rocking.save(small, tmp_path / "small.npz")
    back = rocking.read(tmp_path / "small.npz")
    assert back.table == pytest.approx(small.table, abs=2.5e-3)
    assert back.about == small.about and np.isinf(back.aperture_rad[1])
