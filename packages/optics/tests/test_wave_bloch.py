"""Bloch waves (``wave/bloch.py``): held to the literature on silicon, to the two-beam case that
has a closed form, and to what any solution must conserve."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_optics.wave import bloch


@pytest.fixture(scope="module")
def silicon() -> bloch.Potential:
    return bloch.potential(bloch.silicon(), 100e3, g_max=1.2)


@pytest.fixture(scope="module")
def sto() -> bloch.Potential:
    return bloch.potential(bloch.srtio3(), 300e3, g_max=1.2)


def test_silicon_s_extinction_distances_are_the_textbook_s(silicon) -> None:
    # Hirsch et al.'s table at 100 kV: 60.2, 75.7 and 126.8 nm for a rigid lattice. A lattice
    # at room temperature scatters a little less, so these come out a few percent longer.
    for hkl, book_nm in (((1, 1, 1), 60.2), ((2, 2, 0), 75.7), ((4, 0, 0), 126.8)):
        ours = silicon.extinction_distance_a(hkl) / 10.0
        assert book_nm < ours < 1.06 * book_nm, hkl


def test_a_forbidden_reflection_has_no_potential(silicon) -> None:
    r = silicon.reach
    assert abs(silicon.u[2 + r, r, r]) < 1e-9 * abs(silicon.u[2 + r, 2 + r, r])  # 200 of diamond
    hkl, _, _ = silicon.candidates
    assert not any(tuple(row) == (2, 0, 0) for row in hkl)


def test_the_centring_is_found_and_tells_a_lattice_point_from_an_absent_one(silicon, sto) -> None:
    # Diamond is fcc: four pure translations. Its 200 is a lattice point with no potential (the
    # structure factor's zero), its 100 and 110 are not points of the lattice at all.
    assert len(silicon.cell.translations) == 4 and len(sto.cell.translations) == 1
    on = silicon.cell.on_lattice(np.array([(2, 0, 0), (0, 0, 2), (1, 1, 1), (1, 0, 0), (1, 1, 0)]))
    assert on.tolist() == [True, True, True, False, False]
    assert sto.cell.on_lattice(np.array([(1, 0, 0), (1, 1, 0)])).all()


def test_with_a_floor_a_forbidden_reflection_fills_by_double_diffraction() -> None:
    # Silicon down [110] at 300 kV: 002 is forbidden, and 1-11 + -111 fill it. Without the
    # floor it cannot be a beam; with it, it grows from nothing in a thin crystal.
    cell = bloch.zone_frame(bloch.silicon(), (1, 1, 0))
    pot = bloch.potential(cell, 300e3, g_max=1.5)
    hkl, _, strength = pot.candidates
    assert not any(tuple(row) == (0, 0, 2) for row in hkl)
    floor = 0.05 * float(strength.max())
    waves = bloch.solve(pot, np.array([[0.0, 0.0, 1.0]]), 48, floor=floor)
    chosen = [tuple(row) for row in waves.hkl[0]]
    i002, i111 = chosen.index((0, 0, 2)), chosen.index((1, -1, 1))
    thin = np.abs(bloch.beams(waves, 20.0)[0]) ** 2
    thick = np.abs(bloch.beams(waves, 500.0)[0]) ** 2
    assert thin[i002] < 1e-3 * thin[i111]
    assert thick[i002] > 0.3 * thick[i111]
    # Without the floor the same direction gives the tables' beams, as before.
    plain = bloch.solve(pot, np.array([[0.0, 0.0, 1.0]]), 48)
    assert (0, 0, 2) not in [tuple(row) for row in plain.hkl[0]]


def test_whole_shells_keep_a_zone_s_symmetry_and_carry_free_waves_in_a_batch() -> None:
    # SrTiO3 [001] at 300 kV, every lattice point a candidate: a plain cut at 64 beams keeps
    # part of a shell of equal reflections and the zone's 4mm is broken (one {200} 1.4 times
    # another at 100 nm); with whole shells it is exact. A batch with a direction that keeps
    # more carries the others' extra slots as free waves, which nothing feeds.
    pot = bloch.potential(bloch.srtio3(), 300e3, g_max=1.8)
    floor = 0.05 * float(pot.candidates[2].max())
    family = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0)]

    def level(waves: bloch.Waves, d: int = 0) -> list[float]:
        rows = [tuple(int(v) for v in row) for row in waves.hkl[d]]
        amp = np.abs(bloch.beams(waves, 1000.0)[d]) ** 2
        return [amp[rows.index(h)] if h in rows else 0.0 for h in family]

    zone = np.array([[0.0, 0.0, 1.0]])
    plain = bloch.solve(pot, zone, 64, floor=floor)
    assert plain.hkl.shape[1] == 64
    assert max(level(plain)) / max(min(level(plain)), 1e-30) > 1.2
    whole = bloch.solve(pot, zone, 64, floor=floor, whole_shells=True)
    assert whole.hkl.shape[1] >= 64
    assert max(level(whole)) / min(level(whole)) == pytest.approx(1.0, abs=1e-6)
    directions = np.array([[0.0, 0.0, 1.0], [0.003, 0.001, 1.0]])
    batch = bloch.solve(pot, directions, 64, floor=floor, whole_shells=True)

    def beams_of(waves: bloch.Waves, d: int) -> dict[tuple[int, ...], float]:
        amp = np.abs(bloch.beams(waves, 1000.0)[d]) ** 2
        return {tuple(int(v) for v in row): a for row, a in zip(waves.hkl[d], amp, strict=True)}

    for d in range(2):
        mine = beams_of(batch, d)
        alone = bloch.solve(pot, directions[d : d + 1], 64, floor=floor, whole_shells=True)
        own = beams_of(alone, 0)
        for h, a in own.items():
            assert mine[h] == pytest.approx(a, abs=1e-9)
        assert sum(a for h, a in mine.items() if h not in own) < 1e-12


def test_thermal_absorption_is_a_few_hundred_nanometres_and_grows_with_the_order(silicon) -> None:
    assert 300.0 < silicon.mean_absorption_length_a() / 10.0 < 700.0
    r = silicon.reach
    ratio = [
        float(silicon.u_abs[h + r, k + r, l + r].real / silicon.u[h + r, k + r, l + r].real)
        for h, k, l in ((0, 0, 0), (1, 1, 1), (2, 2, 0), (4, 0, 0))
    ]
    assert ratio == sorted(ratio) and 0.005 < ratio[0] < ratio[-1] < 0.06


def test_a_heavier_and_a_hotter_atom_absorb_more() -> None:
    g = np.array([0.0, 0.5])
    light = bloch.absorptive_factor(8, 0.5, g, 300e3)
    heavy = bloch.absorptive_factor(38, 0.5, g, 300e3)
    hot = bloch.absorptive_factor(38, 1.0, g, 300e3)
    assert np.all(heavy > 5 * light) and hot[0] > 1.2 * heavy[0]
    # A still atom scatters nothing thermally.
    assert bloch.absorptive_factor(38, 0.0, g, 300e3) == pytest.approx(0.0, abs=1e-12)


def test_srtio3_s_100_is_weak_and_its_200_strong(sto) -> None:
    # f_Sr - f_Ti - f_O nearly cancels: the first order of the cube planes is almost absent,
    # and their bands are the second order's.
    assert sto.extinction_distance_a((1, 0, 0)) > 20 * sto.extinction_distance_a((2, 0, 0))
    assert 40.0 < sto.extinction_distance_a((2, 0, 0)) / 10.0 < 90.0
    assert 60.0 < sto.extinction_distance_a((1, 1, 0)) / 10.0 < 110.0


def test_without_absorption_the_beams_keep_every_electron(sto) -> None:
    rng = np.random.default_rng(3)
    d = np.column_stack([rng.uniform(-0.2, 0.2, (40, 2)), np.ones(40)])
    waves = bloch.solve(sto, d, 48)
    still = bloch.Waves(waves.hkl, waves.c, waves.gamma, np.zeros_like(waves.q))
    for t in (50.0, 400.0, 1500.0):
        assert (np.abs(bloch.beams(still, t)) ** 2).sum(axis=1) == pytest.approx(1.0, abs=1e-9)
    assert np.abs(bloch.beams(still, 0.0))[:, 0] == pytest.approx(1.0)
    # With it, fewer come out the thicker the slab, about as the mean absorption says.
    out = (np.abs(bloch.beams(waves, 800.0)) ** 2).sum(axis=1)
    assert np.all(out < 1.0)
    assert np.median(out) == pytest.approx(math.exp(-800.0 / sto.mean_absorption_length_a()), rel=0.1)


def test_two_beams_at_the_bragg_angle_swap_over_one_extinction_distance(silicon) -> None:
    # Tilted to satisfy 220 and solved with that beam alone, the closed form holds: the direct
    # beam goes as cos^2(pi t / xi), xi longer by the slant of the path.
    g = np.array([2.0, 2.0, 0.0]) / 5.431
    across = np.array([-3.0, 3.0, 17.0])  # normal to g
    across /= np.linalg.norm(across)
    k = silicon.k0 * across - g / 2.0  # then 2 k.g + g^2 = 0
    waves = bloch.solve(silicon, k[None, :], 2)
    assert tuple(abs(waves.hkl[0, 1])) == (2, 2, 0)
    still = bloch.Waves(waves.hkl, waves.c, waves.gamma, np.zeros_like(waves.q))
    xi = silicon.extinction_distance_a((2, 2, 0)) * (k[2] / np.linalg.norm(k))
    direct = [abs(bloch.beams(still, t * xi)[0, 0]) ** 2 for t in (0.0, 0.25, 0.5, 1.0)]
    assert direct == pytest.approx([1.0, 0.5, 0.0, 1.0], abs=1e-6)
    # The two Bloch waves are damped differently: one sits on the atoms, one between them.
    assert waves.q[0].max() > 1.5 * waves.q[0].min() > 0.0


def test_the_density_on_the_atoms_is_one_in_vacuum_and_peaks_down_a_zone(sto) -> None:
    d = np.array([[0.0, 0.0, 1.0], [0.171, 0.093, 1.0]])  # the zone, and nowhere in particular
    waves = bloch.solve(sto, d, 64)
    thin = bloch.channelling(sto, waves, np.array([0.01]))
    assert thin[:, 0] == pytest.approx(1.0, abs=1e-3)
    thick = bloch.channelling(sto, waves, np.array([600.0]))[:, 0]
    assert thick[0] > 1.15 > thick[1]  # channelled onto the columns down the zone
    assert 0.5 < thick[1] < 1.0  # elsewhere only absorption is left


def test_the_answer_does_not_hang_on_the_number_of_beams(sto) -> None:
    d = np.array([[0.02, 0.0, 1.0], [0.05, 0.03, 1.0], [0.16, 0.11, 1.0]])
    few = bloch.channelling(sto, bloch.solve(sto, d, 64), np.array([1000.0]))
    many = bloch.channelling(sto, bloch.solve(sto, d, 128), np.array([1000.0]))
    assert few == pytest.approx(many, rel=0.06)


def test_a_direction_along_the_surface_is_refused(sto) -> None:
    with pytest.raises(ValueError, match="through the slab"):
        bloch.solve(sto, np.array([[1.0, 0.0, 0.1]]), 16)
