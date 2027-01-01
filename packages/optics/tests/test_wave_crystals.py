"""Crystals from CIF files down any zone (``wave/cif.py``, ``bloch.zone_frame``,
``wave/symmetry.py``, ``wave/tables.py``).

The general cell is held to the orthogonal one it replaces: the same crystal written on
orthogonal axes along the zone (the only kind of cell the Bloch-wave code took before) must
give the same waves. A table that copies by symmetry is held to the same table computed at
every point. The literature is held where it reaches: silicon's extinction distances are
``test_wave_bloch``'s, and wurtzite's polarity is a symmetry it must not be given.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from autoacem_optics.wave import bloch, cif, columns, kikuchi, rocking, symmetry, tables


def _repeat_along(lattice: np.ndarray, axis: np.ndarray, reach: int = 4) -> float:
    """The shortest lattice vector along ``axis``, Å."""
    best = math.inf
    for n in itertools.product(range(-reach, reach + 1), repeat=3):
        if not any(n):
            continue
        r = np.asarray(n) @ lattice
        length = float(np.linalg.norm(r))
        if np.linalg.norm(np.cross(r, axis)) < 1e-6 * length and r @ axis > 0 and length < best:
            best = length
    return best


def _orthogonal(cell: bloch.Cell) -> bloch.Cell:
    """The same crystal as ``cell`` (in its zone's frame) on orthogonal axes along ``x``,
    ``y``, ``z``: every atom of a block of cells, folded into the orthogonal cell."""
    lattice = cell.lattice
    repeats = np.array([_repeat_along(lattice, e) for e in np.eye(3)])
    folded: dict[tuple, bloch.Site] = {}
    for site in cell.sites:
        for shift in itertools.product(range(-4, 5), repeat=3):
            f = ((np.asarray(site.xyz) + shift) @ lattice) / repeats
            if np.any(f < -1e-6) or np.any(f >= 1.0 - 1e-6):
                continue
            key = tuple(np.round(f % 1.0, 6) % 1.0)
            folded[key] = bloch.Site(site.z, tuple(float(v) for v in f % 1.0), site.b_a2, site.occ)
    return bloch.Cell(abc_a=tuple(float(v) for v in repeats), sites=tuple(folded.values()))


def _density(cell: bloch.Cell, ht_v: float = 300e3, n: int = 10) -> np.ndarray:
    pot = bloch.potential(cell, ht_v, 1.3)
    rng = np.random.default_rng(4)
    d = np.column_stack([rng.uniform(-0.25, 0.25, (n, 2)), np.ones(n)])
    return bloch.channelling(pot, bloch.solve(pot, d, 48), np.array([300.0, 1200.0]))


# -- reading a CIF ---------------------------------------------------------------------------


def test_the_shipped_crystals_read_as_their_cells() -> None:
    assert cif.names() == ["Al2O3", "AlN", "GaN", "MgO", "Si", "SiC", "SrTiO3"]
    sto, record = cif.shipped("SrTiO3")
    assert np.allclose(sto.lattice, bloch.srtio3().lattice, atol=1e-12)
    assert sorted((s.z, s.xyz, s.b_a2) for s in sto.sites) == sorted(
        (s.z, s.xyz, s.b_a2) for s in bloch.srtio3().sites
    )
    assert record["defaulted"] == []
    si, _ = cif.shipped("Si")
    assert sorted(s.xyz for s in si.sites) == sorted(s.xyz for s in bloch.silicon().sites)


def test_the_scene_package_s_cells_read_whole_with_nothing_defaulted() -> None:
    """AlN, 4H-SiC, sapphire and MgO, written from the scene package's cells (2026-11-22) as P1
    files: every atom listed, every B given, the formula's ratio in the cell."""
    ratio = {"AlN": {13: 2, 7: 2}, "SiC": {14: 4, 6: 4}, "Al2O3": {13: 12, 8: 18}, "MgO": {12: 4, 8: 4}}
    for name, counts in ratio.items():
        cell, record = cif.shipped(name)
        assert record["defaulted"] == [] and record["operations"] == 1, name
        seen: dict[int, int] = {}
        for site in cell.sites:
            seen[site.z] = seen.get(site.z, 0) + 1
        assert seen == counts, name


def test_wurtzite_s_two_formula_units_come_from_its_twelve_operations() -> None:
    gan, record = cif.shipped("GaN")
    assert record["operations"] == 12 and record["atoms"] == 4
    assert sorted(s.z for s in gan.sites) == [7, 7, 31, 31]
    angle = math.degrees(math.acos(gan.lattice[0] @ gan.lattice[1] / 3.189**2))
    assert angle == pytest.approx(120.0)
    ga = sorted(s.xyz for s in gan.sites if s.z == 31)
    assert ga[0] == pytest.approx((1 / 3, 2 / 3, 0.0), abs=1e-5)
    assert ga[1] == pytest.approx((2 / 3, 1 / 3, 0.5), abs=1e-5)


def test_a_cif_s_conventions_are_read() -> None:
    text = """
data_test
# a made-up crystal, to exercise the reader
_cell_length_a 4.0(1)
_cell_length_b 5.0
_cell_length_c 6.0
_cell_angle_alpha 90
_cell_angle_beta 90.0
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
-x,-y,z+1/2
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Fe1 0.1 0.2 0.3 0.5 0.01
O1 0 0 0 1 ?
data_second
_cell_length_a 99
"""
    cell, record = cif.read(text, default_b_a2=0.7)
    assert cell.abc_a == pytest.approx((4.0, 5.0, 6.0))
    fe = [s for s in cell.sites if s.z == 26]
    assert len(fe) == 2 and fe[0].occ == 0.5 and fe[0].b_a2 == pytest.approx(8 * math.pi**2 * 0.01)
    assert min(s.xyz for s in fe) == pytest.approx((0.1, 0.2, 0.3))
    o = [s for s in cell.sites if s.z == 8]
    assert len(o) == 2 and o[0].b_a2 == 0.7  # (0,0,0) and (0,0,1/2): the screw moves it
    assert record["defaulted"] == ["O1"]


@pytest.mark.parametrize(
    ("symbol", "z"), [("Sr2+", 38), ("O1-", 8), ("Ga", 31), ("O1", 8), ("Co1", 27), ("C12", 6)]
)
def test_an_element_is_read_from_a_type_symbol_or_a_label(symbol, z) -> None:
    assert cif.element_number(symbol) == z


def test_operations_parse_as_written() -> None:
    m, t = cif.operation("x-y, -y+1/2, -z+0.25")
    assert m.tolist() == [[1, -1, 0], [0, -1, 0], [0, 0, -1]]
    assert t.tolist() == [0.0, 0.5, 0.25]


# -- any cell, down any zone ---------------------------------------------------------------


def test_a_cubic_cell_down_001_is_left_as_it_was() -> None:
    turned = bloch.zone_frame(bloch.srtio3(), (0, 0, 1))
    assert np.allclose(turned.lattice, bloch.srtio3().lattice)
    assert turned.zone == (0, 0, 1)


def test_the_zone_lies_along_the_beam_and_the_first_plane_along_x() -> None:
    gan, _ = cif.shipped("GaN")
    for zone in ((0, 0, 1), (1, 1, 0), (2, 1, 0), (1, 0, 1)):
        turned = bloch.zone_frame(gan, zone)
        along = np.asarray(zone) @ turned.lattice
        assert along[:2] == pytest.approx([0.0, 0.0], abs=1e-9) and along[2] > 0.0
        b1, b2, plane = symmetry.plane_basis(turned)
        assert plane[0, 1] == pytest.approx(0.0, abs=1e-12) and plane[0, 0] > 0.0
        assert np.cross(b1, b2).tolist() == [v // math.gcd(*zone) for v in zone]
        assert plane[0, 0] * plane[1, 1] - plane[0, 1] * plane[1, 0] > 0.0  # G2 anticlockwise
    with pytest.raises(ValueError, match="not a plane of the zone"):
        bloch.zone_frame(gan, (0, 0, 1), first=(0, 0, 2))


@pytest.mark.parametrize(
    ("name", "zone"),
    [("Si", (1, 1, 0)), ("Si", (1, 1, 1)), ("GaN", (0, 0, 1)), ("GaN", (1, 1, 0)), ("GaN", (2, 1, 0))],
)
def test_a_turned_cell_gives_the_waves_of_the_same_crystal_on_orthogonal_axes(name, zone) -> None:
    turned = bloch.zone_frame(cif.shipped(name)[0], zone)
    square = _orthogonal(turned)
    density = _density(turned)
    assert density == pytest.approx(_density(square), abs=1e-9)
    assert 0.3 < float(density.min()) and float(density.max()) < 3.0


def test_a_part_filled_site_scatters_that_much_less() -> None:
    full = bloch.potential(bloch.srtio3(), 300e3, 1.0)
    half = bloch.Cell(
        abc_a=(3.905,) * 3,
        sites=tuple(bloch.Site(s.z, s.xyz, s.b_a2, 0.5 if s.z == 38 else 1.0) for s in bloch.srtio3().sites),
    )
    pot = bloch.potential(half, 300e3, 1.0)
    r = full.reach
    sr_only = (full.u - pot.u)[r, r, r]  # what half the strontium took away, at g = 0
    one_sr = bloch.potential(bloch.Cell((3.905,) * 3, (bloch.Site(38, (0, 0, 0), 0.62),)), 300e3, 1.0)
    assert sr_only == pytest.approx(0.5 * one_sr.u[r, r, r], rel=1e-9)


# -- symmetry ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "zone", "zone_ops"),
    [
        ("SrTiO3", (0, 0, 1), symmetry.CUBIC_001),
        ("Si", (1, 1, 0), ("1", "2", "mx", "my")),
        ("Si", (1, 1, 1), ("1", "mx")),
        ("GaN", (0, 0, 1), ("1", "2", "mx", "my")),
        # Down [11-20] wurtzite's c axis lies in the plane, along x (c* is the zone's shortest
        # reflection), and its polarity is real: the mirror through c (my) survives, the one
        # that flips +c and -c (mx) does not, nor the turn by a half.
        ("GaN", (1, 1, 0), ("1", "my")),
    ],
)
def test_the_symmetry_found_is_the_zone_s(name, zone, zone_ops) -> None:
    turned = bloch.zone_frame(cif.shipped(name)[0], zone)
    assert symmetry.zone_symmetry(turned, 300e3) == zone_ops


def test_a_cell_close_to_cubic_is_not_taken_as_cubic() -> None:
    near = bloch.Cell(abc_a=(3.905, 3.905, 3.95), sites=bloch.srtio3().sites)
    stretched = bloch.zone_frame(near, (1, 0, 0))
    assert symmetry.zone_symmetry(stretched, 300e3) == ("1", "2", "mx", "my")


def test_the_columns_origin_moves_to_silicon_s_dumbbell_centre() -> None:
    turned = bloch.zone_frame(bloch.silicon(), (1, 1, 0))
    pot = bloch.potential(turned, 300e3, 1.4)
    assert symmetry.plane_symmetry(pot) == ("1", "my")  # about an atom: one mirror
    shift, kept = symmetry.plane_origin(pot)
    assert kept == ("1", "2", "mx", "my")
    assert np.abs(shift).tolist() == pytest.approx([0.125, 0.125, 0.125])
    sto = bloch.potential(bloch.srtio3(), 300e3, 1.4)
    assert symmetry.plane_origin(sto) == (pytest.approx(np.zeros(3)), symmetry.CUBIC_001)


def test_representatives_cover_the_grid_once_per_set() -> None:
    # An octant with its edges, a quadrant with its axes, everything.
    for names, count in ((symmetry.CUBIC_001, 21 * 22 // 2), (("1", "2", "mx", "my"), 21 * 21), (("1",), 41 * 41)):
        points, index = symmetry.representatives(20, names)
        assert len(points) == count
        assert index.max() == len(points) - 1 and set(np.unique(index)) == set(range(len(points)))


# -- tables that copy by symmetry --------------------------------------------------------


@pytest.fixture(scope="module")
def si110() -> bloch.Cell:
    return bloch.zone_frame(bloch.silicon(), (1, 1, 0))


def test_a_kikuchi_table_copied_by_symmetry_is_the_one_computed_everywhere(si110, tmp_path) -> None:
    small = {"thickness_a": np.array([400.0, 900.0]), "extent": 0.03, "step": 0.003,
             "n_beams": 24, "g_max": 1.0, "oversample": 1, "workers": 1}  # fmt: skip
    copied = kikuchi.compute(si110, 300e3, **small)
    every = kikuchi.compute(si110, 300e3, symmetry_ops=("1",), **small)
    assert copied.about["symmetry"] == ["1", "2", "mx", "my"]
    assert copied.pattern == pytest.approx(every.pattern, abs=1e-6)
    kikuchi.save(copied, tmp_path / "k.npz")
    back = kikuchi.read(tmp_path / "k.npz")
    assert back.pattern == pytest.approx(copied.pattern, abs=2e-3)
    assert kikuchi.cell_of(back) == si110
    # No diagonal mirror down [110]: the table is not its own transpose.
    assert not np.allclose(back.pattern, np.transpose(back.pattern, (0, 2, 1)), atol=1e-3)


def test_a_rocking_table_copied_by_symmetry_is_the_one_computed_everywhere(si110) -> None:
    small = {"thickness_a": np.array([600.0]), "aperture_rad": np.array([5e-3, np.inf]),
             "extent": 0.03, "step": 0.003, "n_beams": 24, "g_max": 1.0, "oversample": 1,
             "workers": 1}  # fmt: skip
    copied = rocking.compute(si110, 300e3, **small)
    every = rocking.compute(si110, 300e3, symmetry_ops=("1",), **small)
    assert copied.table == pytest.approx(every.table, abs=1e-6)


@pytest.mark.parametrize(("name", "zone"), [("Si", (1, 1, 0)), ("GaN", (0, 0, 1))])
def test_a_columns_table_copied_by_symmetry_is_the_one_computed_everywhere(name, zone, tmp_path) -> None:
    turned = bloch.zone_frame(cif.shipped(name)[0], zone)
    small = {"aperture_rad": 12e-3, "thickness_a": np.array([200.0, 800.0]),
             "tilt_ladder_rad": (0.0, 6e-3, 14e-3), "reach": 3, "cells": 2, "workers": 1}  # fmt: skip
    copied = columns.compute(turned, 300e3, **small)
    shifted = bloch.cell_of(copied.about)
    every = columns.compute(shifted, 300e3, symmetry_ops=("1",), **small)
    keep = np.abs(copied.table).max(axis=(0, 1, 2)) > 0.0  # the disc a hexagonal basis keeps
    scale = float(np.abs(every.table).max())
    assert copied.table[..., keep] == pytest.approx(every.table[..., keep], abs=1e-6 * scale)
    columns.save(copied, tmp_path / "c.npz")
    back = columns.read(tmp_path / "c.npz")
    assert back.table == pytest.approx(copied.table, rel=1e-5, abs=1e-6 * scale)
    assert back.plane_g == pytest.approx(symmetry.plane_basis(shifted)[2])


def test_the_columns_terms_draw_the_projected_cell() -> None:
    turned = bloch.zone_frame(cif.shipped("GaN")[0], (0, 0, 1))
    made = columns.compute(
        turned, 300e3, aperture_rad=20e-3, thickness_a=np.array([100.0]),
        tilt_ladder_rad=(0.0, 10e-3), reach=3, cells=2, workers=1,
    )  # fmt: skip
    cell = made.plane_cell_a
    assert np.linalg.norm(cell, axis=1) == pytest.approx([3.189, 3.189])
    terms = made.terms((0.0, 0.0), 100.0)
    g = made.plane_g

    def at(r: np.ndarray) -> float:
        return 1.0 + sum(2.0 * (c * np.exp(2j * math.pi * ((m * g[0] + n * g[1]) @ r))).real for m, n, c in terms)

    # The pattern repeats on the projected cell, and the columns are brightest on the atoms.
    rng = np.random.default_rng(2)
    for r in rng.uniform(-3.0, 3.0, (5, 2)):
        assert at(r) == pytest.approx(at(r + cell[0]), abs=1e-9)
        assert at(r) == pytest.approx(at(r + cell[1]), abs=1e-9)
    shift = np.asarray(made.about["origin"])
    ga = ((np.array([1 / 3, 2 / 3, 0.0]) - shift) @ turned.lattice)[:2]
    hollow = ((np.array([0.0, 0.0, 0.0]) - shift) @ turned.lattice)[:2]  # no column at the corner
    assert at(ga) > 1.5 and at(hollow) < 1.0


# -- the cache ---------------------------------------------------------------------------


def test_a_table_is_computed_once_and_read_after(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AUTOACEM_BLOCH_TABLES", str(tmp_path))
    small = {"extent": 0.01, "step_deg": 0.2, "n_beams": 16, "g_max": 0.8, "oversample": 1,
             "thickness_nm": [40.0]}  # fmt: skip
    made = tables.table("kikuchi", "Si", (1, 1, 0), workers=1, **small)
    kept = list(tmp_path.glob("kikuchi-si-110-300kv-v1-*.npz"))
    assert len(kept) == 1 and kept[0] == tables.path_for("kikuchi", "Si", (1, 1, 0), 300e3, **small)
    assert made.about["recipe"]["crystal"] == "Si" and made.about["recipe"]["zone"] == [1, 1, 0]
    stamp = kept[0].stat().st_mtime_ns
    tables._cached.cache_clear()
    again = tables.table("kikuchi", "Si", (1, 1, 0), workers=1, compute=False, **small)
    assert kept[0].stat().st_mtime_ns == stamp and np.array_equal(again.pattern, made.pattern)
    with pytest.raises(FileNotFoundError, match="no kikuchi table kept"):
        tables.table("kikuchi", "Si", (1, 1, 1), workers=1, compute=False, **small)
    # A different setting, crystal or zone is a different name.
    assert tables.path_for("kikuchi", "Si", (1, 1, 0), 300e3, **{**small, "n_beams": 17}) != kept[0]
    assert tables.path_for("kikuchi", "Si", (1, 1, 0), 200e3, **small) != kept[0]
    with pytest.raises(ValueError, match="give aperture_mrad"):
        tables.path_for("columns", "Si", (1, 1, 0), 300e3)


@pytest.mark.parametrize(
    ("spec", "crystal", "zone"),
    [("Si [110]", "Si", (1, 1, 0)), ("GaN [2 -1 0]", "GaN", (2, -1, 0)), ("SrTiO3[0,0,1]", "SrTiO3", (0, 0, 1)),
     ("/data/x y.cif [1 0 12]", "/data/x y.cif", (1, 0, 12))],
)
def test_a_crystal_and_zone_are_read_as_people_write_them(spec, crystal, zone) -> None:
    assert tables.parse_spec(spec) == (crystal, zone)


def test_a_shipped_table_still_resolves_by_its_file_name() -> None:
    assert tables.resolve("kikuchi", kikuchi.SRTIO3_001, 300e3) is kikuchi.load(kikuchi.SRTIO3_001)
    with pytest.raises(ValueError, match="crystal and a zone"):
        tables.parse_spec("Si 110")
    with pytest.raises(ValueError, match="give aperture_rad"):
        tables.resolve("columns", "Si [110]", 300e3)
