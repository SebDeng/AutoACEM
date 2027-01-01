"""Atomic columns under a focused probe (``wave/columns.py``): the thin crystal that has a
closed form, the shipped table against the code, and what tilt and thickness do."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_optics.wave import bloch, columns


@pytest.fixture(scope="module")
def table() -> columns.Columns:
    return columns.load()


def test_a_crystal_too_thin_to_channel_shows_its_atoms_as_they_are() -> None:
    pot = bloch.potential(bloch.srtio3(), 300e3, 1.6)
    o, pairs = columns.object_function(
        pot, aperture_rad=15e-3, tilt_rad=(0.0, 0.0), thickness_a=np.array([3.0]), reach=4, margin=0.6
    )
    r, big = 4, pot.reach
    for h, k in ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)):
        atoms = pot.site[h + big, k + big, big].real  # where the atoms are, Z^2 each
        assert o[0, r + h, r + k].real / 3.0 == pytest.approx(atoms, rel=0.04, abs=0.01), (h, k)
        assert abs(o[0, r + h, r + k].imag) < 1e-9
    # The pairs of beams are the perfect probe's transfer: most at zero, fewer the finer.
    assert pairs[r, r] == pairs.max()
    assert pairs[r + 1, r] > pairs[r + 2, r] > pairs[r + 3, r] > pairs[r + 4, r] > 0


def test_the_shipped_table_says_what_it_is_of(table) -> None:
    about = table.about
    assert about["ht_v"] == 300e3 and about["aperture_rad"] == pytest.approx(30e-3)
    assert about["abc_a"] == [3.905, 3.905, 3.905]
    assert table.tilts[0] == -table.tilts[-1] == pytest.approx(-50e-3) and table.tilts[9] == 0.0
    assert list(table.thickness_a) == [50.0, 100.0, 200.0, 400.0, 600.0, 900.0, 1300.0, 2000.0]


def test_the_shipped_table_is_what_the_code_computes(table) -> None:
    about = table.about
    g_max = 2.0 * (about["aperture_rad"] / bloch.wavelength_a(about["ht_v"]) + 0.7) + 0.3
    pot = bloch.potential(bloch.srtio3(), about["ht_v"], g_max)
    fresh, _ = columns.object_function(
        pot, aperture_rad=about["aperture_rad"], tilt_rad=(9e-3, 3e-3),
        thickness_a=np.array([900.0]), reach=table.reach, cells=about["cells"],
    )  # fmt: skip
    stored = table.table[9 + 3, 9 + 1, 5]
    assert stored == pytest.approx(fresh[0], rel=1e-4, abs=1e-4 * abs(fresh[0]).max())


def _share(table, tilt, nm, hk) -> float:
    o = table.object_at(tilt, nm * 10.0)
    r = table.reach
    return float(abs(o[r - hk[0], r - hk[1]]) / o[r, r].real)


def test_a_thicker_crystal_shows_its_columns_less(table) -> None:
    # What runs along the columns is a share of the probe, and the rest fills in between.
    for hk in ((1, 1), (2, 0), (2, 2)):
        shares = [_share(table, (0.0, 0.0), nm, hk) for nm in (5.0, 20.0, 60.0, 140.0)]
        assert shares == sorted(shares, reverse=True) and shares[0] > 3.0 * shares[-1], hk
    assert 0.1 < _share(table, (0.0, 0.0), 100.0, (2, 0)) < 0.25
    # A film thinner than the first table is simply less of it: the same picture.
    assert _share(table, (0.0, 0.0), 2.0, (2, 0)) == pytest.approx(_share(table, (0.0, 0.0), 5.0, (2, 0)))


def test_a_tilt_takes_the_fringes_across_it_and_leaves_those_along_it(table) -> None:
    on = _share(table, (0.0, 0.0), 100.0, (2, 0))
    # Tilted along x, the (0k0) planes stay edge-on and the (h00) planes do not.
    assert _share(table, (28e-3, 0.0), 100.0, (2, 0)) < 0.25 * on
    assert _share(table, (28e-3, 0.0), 100.0, (0, 2)) > 0.9 * on
    # A few milliradians do little under a 30 mrad probe.
    assert _share(table, (6e-3, 0.0), 100.0, (2, 0)) > 0.9 * on
    # Halfway between the two planes both sets go.
    assert _share(table, (38e-3, 38e-3), 100.0, (2, 0)) < 0.2 * on
    assert _share(table, (38e-3, 38e-3), 100.0, (1, -1)) > 0.1  # along the (1 -1 0) planes


def test_the_table_has_the_square_lattice_s_symmetry(table) -> None:
    here = table.object_at((16e-3, 6e-3), 600.0)
    assert table.object_at((6e-3, 16e-3), 600.0) == pytest.approx(here.T)
    assert table.object_at((-16e-3, 6e-3), 600.0) == pytest.approx(here[::-1, :])
    assert table.object_at((16e-3, -6e-3), 600.0) == pytest.approx(here[:, ::-1])


def test_far_off_the_zone_only_a_plane_the_beam_runs_along_keeps_its_fringes(table) -> None:
    far = 150e-3
    turn = math.radians(22.5)  # between the planes
    lost = (far * math.cos(turn), far * math.sin(turn))
    for hk in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)):
        assert _share(table, lost, 100.0, hk) < 0.01, hk
    assert _share(table, (far, 0.0), 100.0, (0, 2)) == pytest.approx(_share(table, (50e-3, 0.0), 100.0, (0, 2)))
    assert _share(table, (far, 0.0), 100.0, (2, 0)) < 0.01


def test_the_terms_draw_the_columns_where_the_atoms_are(table) -> None:
    terms = table.terms((0.0, 0.0), 300.0)
    assert all(h > 0 or (h == 0 and k > 0) for h, k, _ in terms)

    def at(x: float, y: float) -> float:
        return 1.0 + sum(2.0 * (c * np.exp(2j * math.pi * (h * x + k * y))).real for h, k, c in terms)

    sr, ti_o, o, between = at(0.0, 0.0), at(0.5, 0.5), at(0.5, 0.0), at(0.25, 0.25)
    assert sr > ti_o > o > between and sr > 2.0 and between < 0.8
    # The mean signal hardly knows the zone: a 30 mrad cone averages over it.
    r = table.reach
    on = table.object_at((0.0, 0.0), 1000.0)[r, r].real
    off = table.object_at((50e-3, 20e-3), 1000.0)[r, r].real
    assert on == pytest.approx(off, rel=0.12)
