"""Crystals: cells, reciprocal bases, structure factors, extinction distances, reflection sets."""

from __future__ import annotations

import math

import numpy as np
import pytest
from autoacem_optics.wave.lobato import scattering_factor

from autoacem_scene import crystals as cx
from autoacem_scene.scattering import gamma, wavelength_a

#: A hexagonal close-packed test crystal (Mg-like cell), to exercise a non-orthogonal basis.
HCP = cx.Crystal(
    "hcp-test",
    3.209,
    3.209,
    5.211,
    90.0,
    90.0,
    120.0,
    ((12, 1.0 / 3.0, 2.0 / 3.0, 0.25), (12, 2.0 / 3.0, 1.0 / 3.0, 0.75)),
    1.0,
)


def test_the_crystals_carry_their_standard_cells():
    expected = {
        "Si": (5.431, 8),
        "SrTiO3": (3.905, 5),
        "Au": (4.078, 4),
        "Cu": (3.615, 4),
        "Pt": (3.924, 4),
        "Mo": (3.147, 2),
    }
    assert set(expected) <= set(cx.CRYSTALS)
    for name, (a, n_atoms) in expected.items():
        cr = cx.crystal(name)
        assert (cr.a, cr.b, cr.c) == (a, a, a)
        assert (cr.alpha_deg, cr.beta_deg, cr.gamma_deg) == (90.0, 90.0, 90.0)
        assert len(cr.atoms) == n_atoms
        assert 0.1 <= cr.b_iso_a2 <= 1.0
        assert cr.source
        assert cx.cell_volume_a3(cr) == pytest.approx(a**3)


def test_unknown_crystal_names_the_known_ones():
    with pytest.raises(KeyError, match="SrTiO3"):
        cx.crystal("unobtainium")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"a": -1.0},
        {"alpha_deg": 0.0},
        {"alpha_deg": 130.0, "beta_deg": 130.0, "gamma_deg": 130.0},  # no such cell
        {"atoms": ()},
        {"atoms": ((0, 0.0, 0.0, 0.0),)},
        {"b_iso_a2": -0.1},
    ],
)
def test_bad_crystals_are_refused(kwargs):
    base = {
        "name": "x",
        "a": 4.0,
        "b": 4.0,
        "c": 4.0,
        "alpha_deg": 90.0,
        "beta_deg": 90.0,
        "gamma_deg": 90.0,
        "atoms": ((29, 0.0, 0.0, 0.0),),
        "b_iso_a2": 0.5,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        cx.Crystal(**base)


@pytest.mark.parametrize("cr", [cx.crystal("Si"), HCP], ids=["cubic", "hexagonal"])
def test_reciprocal_basis_is_dual_to_the_direct_basis(cr):
    a = cx.direct_basis(cr)
    b = cx.reciprocal_basis(cr)
    np.testing.assert_allclose(a @ b.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), [cr.a, cr.b, cr.c], rtol=1e-12)
    assert abs(np.linalg.det(a)) == pytest.approx(cx.cell_volume_a3(cr), rel=1e-12)


def test_d_spacings_follow_the_textbook_formulas():
    si = cx.crystal("Si")
    for hkl in [(1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0)]:
        assert cx.d_spacing(si, hkl) == pytest.approx(5.431 / math.sqrt(sum(h * h for h in hkl)))
    # Hexagonal: 1/d^2 = 4/3 (h^2 + hk + k^2)/a^2 + l^2/c^2.
    for hkl in [(1, 0, 0), (1, 1, 0), (0, 0, 2), (1, 0, 1)]:
        h, k, l = hkl
        inv_d2 = 4.0 / 3.0 * (h * h + h * k + k * k) / HCP.a**2 + l * l / HCP.c**2
        assert cx.d_spacing(HCP, hkl) == pytest.approx(1.0 / math.sqrt(inv_d2), rel=1e-12)
    d = cx.d_spacing(si, np.array([[1, 1, 1], [2, 2, 0]]))
    assert d.shape == (2,)


@pytest.mark.parametrize(
    ("name", "forbidden", "allowed"),
    [
        ("Si", [(2, 0, 0), (2, 2, 2), (4, 2, 0), (1, 1, 0)], [(1, 1, 1), (2, 2, 0), (4, 0, 0)]),
        ("Au", [(1, 0, 0), (1, 1, 0), (2, 1, 0)], [(1, 1, 1), (2, 0, 0), (2, 2, 0)]),
        ("Mo", [(1, 0, 0), (1, 1, 1), (2, 1, 0)], [(1, 1, 0), (2, 0, 0), (2, 1, 1)]),
    ],
)
def test_forbidden_reflections_vanish_and_never_diffract(name, forbidden, allowed):
    cr = cx.crystal(name)
    f000 = abs(cx.structure_factor_a(cr, (0, 0, 0), 300e3))
    for hkl in forbidden:
        assert abs(cx.structure_factor_a(cr, hkl, 300e3)) < 1e-9 * f000
        assert cx.extinction_distance_a(cr, hkl, 300e3) == math.inf
    for hkl in allowed:
        assert abs(cx.structure_factor_a(cr, hkl, 300e3)) > 0.01 * f000
        assert math.isfinite(cx.extinction_distance_a(cr, hkl, 300e3))


def test_si_111_structure_factor_matches_its_closed_form():
    # Diamond: F_111 = 4 (1 - i) f(g) exp(-B g^2 / 4), times gamma (relativistic).
    si = cx.crystal("Si")
    ht = 200e3
    g2 = 3.0 / 5.431**2
    f = float(scattering_factor(14, g2))
    expected = gamma(ht) * 4.0 * (1.0 - 1.0j) * f * math.exp(-si.b_iso_a2 * g2 / 4.0)
    got = cx.structure_factor_a(si, (1, 1, 1), ht)
    assert got.real == pytest.approx(expected.real, rel=1e-12)
    assert got.imag == pytest.approx(expected.imag, rel=1e-12)


def test_structure_factor_scales_with_gamma_and_obeys_friedels_law():
    sto = cx.crystal("SrTiO3")
    for hkl in [(1, 0, 0), (1, 1, 0), (2, 1, 1)]:
        f100 = cx.structure_factor_a(sto, hkl, 100e3)
        f300 = cx.structure_factor_a(sto, hkl, 300e3)
        assert f300 / f100 == pytest.approx(gamma(300e3) / gamma(100e3), rel=1e-12)
        minus = cx.structure_factor_a(sto, tuple(-h for h in hkl), 300e3)
        assert minus == pytest.approx(np.conj(f300), rel=1e-12)
    many = cx.structure_factor_a(sto, np.array([[1, 0, 0], [1, 1, 0]]), 300e3)
    assert many.shape == (2,) and many.dtype == np.complex128


def test_the_debye_waller_factor_damps_high_orders_more():
    au = cx.crystal("Au")
    cold = cx.Crystal(**{**au.__dict__, "b_iso_a2": 0.0})
    for hkl in [(1, 1, 1), (4, 0, 0)]:
        g2 = sum(h * h for h in hkl) / au.a**2
        ratio = abs(cx.structure_factor_a(au, hkl, 300e3)) / abs(
            cx.structure_factor_a(cold, hkl, 300e3)
        )
        assert ratio == pytest.approx(math.exp(-au.b_iso_a2 * g2 / 4.0), rel=1e-12)


# Two-beam extinction distances at 100 kV, nm: the classic table as reproduced in Liao,
# Practical Electron Microscopy and Database, table 4148 (globalsino.com/EM/page4148.html,
# read 2026-10-14). Its Pt and Mo rows disagree with this calculation and with its own Au
# row scaled by cell and scattering factor (crystals module docstring), so they are not used.
LITERATURE_XI_NM_100KV = [
    ("Si", (1, 1, 1), 60.2),
    ("Si", (2, 2, 0), 75.7),
    ("Si", (4, 0, 0), 126.8),
    ("Cu", (1, 1, 1), 28.6),
    ("Cu", (2, 0, 0), 32.6),
    ("Cu", (2, 2, 0), 47.3),
    ("Au", (1, 1, 1), 18.3),
    ("Au", (2, 0, 0), 20.2),
    ("Au", (2, 2, 0), 27.8),
]


@pytest.mark.parametrize(("name", "hkl", "xi_nm"), LITERATURE_XI_NM_100KV)
def test_extinction_distances_match_the_literature_table(name, hkl, xi_nm):
    xi = cx.extinction_distance_a(cx.crystal(name), hkl, 100e3) / 10.0
    assert xi == pytest.approx(xi_nm, rel=0.10)


def test_extinction_distance_is_pi_v_over_lambda_f_and_grows_with_voltage():
    cu = cx.crystal("Cu")
    for ht in (80e3, 300e3):
        f = abs(cx.structure_factor_a(cu, (1, 1, 1), ht))
        assert cx.extinction_distance_a(cu, (1, 1, 1), ht) == pytest.approx(
            math.pi * cu.a**3 / (wavelength_a(ht) * f), rel=1e-12
        )
    ratio = cx.extinction_distance_a(cu, (1, 1, 1), 300e3) / cx.extinction_distance_a(
        cu, (1, 1, 1), 100e3
    )
    expected = (wavelength_a(100e3) * gamma(100e3)) / (wavelength_a(300e3) * gamma(300e3))
    assert ratio == pytest.approx(expected, rel=1e-12)


def test_bragg_angle_is_twice_arcsin_lambda_over_2d():
    si = cx.crystal("Si")
    tt = cx.bragg_two_theta_rad(si, (1, 1, 1), 300e3)
    assert tt == pytest.approx(2.0 * math.asin(wavelength_a(300e3) * math.sqrt(3) / (2 * 5.431)))
    assert tt == pytest.approx(6.28e-3, rel=0.01)  # ~ lambda / d


def test_low_order_reflections_of_si_are_the_allowed_shells_in_order():
    si = cx.crystal("Si")
    r = cx.low_order_reflections(si, 300e3, 0.8, max_count=None)
    families = [tuple(sorted(np.abs(h).tolist(), reverse=True)) for h in r.hkl]
    assert families[:8] == [(1, 1, 1)] * 8
    assert families[8:20] == [(2, 2, 0)] * 12
    assert families[20:44] == [(3, 1, 1)] * 24
    assert families[44:50] == [(4, 0, 0)] * 6
    assert len(r) == 50  # |g| <= 0.8 1/A; no {200}, {222}, {420}: forbidden
    assert np.all(np.diff(np.linalg.norm(r.g, axis=1)) >= -1e-12)
    keys = set(r.keys)
    assert all((-h, -k, -l) in keys for h, k, l in keys)  # Friedel pairs
    # Every field agrees with the scalar functions.
    for j in (0, 9, 30, 47):
        hkl = tuple(r.hkl[j])
        assert r.xi_a[j] == pytest.approx(cx.extinction_distance_a(si, hkl, 300e3), rel=1e-12)
        assert r.d_a[j] == pytest.approx(cx.d_spacing(si, hkl), rel=1e-12)
        assert r.two_theta_rad[j] == pytest.approx(
            cx.bragg_two_theta_rad(si, hkl, 300e3), rel=1e-12
        )
        assert r.f_abs_a[j] == pytest.approx(abs(cx.structure_factor_a(si, hkl, 300e3)))
        np.testing.assert_allclose(r.g[j], cx.g_vectors(si, hkl))
    assert r.ht_v == 300e3 and r.crystal_name == "Si"


def test_max_count_keeps_whole_shells_and_min_relative_f_cuts_weak_ones():
    si = cx.crystal("Si")
    assert len(cx.low_order_reflections(si, 300e3, 0.8, max_count=19)) == 8
    assert len(cx.low_order_reflections(si, 300e3, 0.8, max_count=20)) == 20
    assert len(cx.low_order_reflections(si, 300e3, 0.8, max_count=1)) == 8  # first shell kept
    strong = cx.low_order_reflections(si, 300e3, 0.8, min_relative_f=0.9, max_count=None)
    assert len(strong) == 8  # only {111} reaches 90% of the strongest |F|
    with pytest.raises(ValueError):
        cx.low_order_reflections(si, 300e3, -1.0)
    with pytest.raises(ValueError):
        cx.low_order_reflections(si, 300e3, 0.8, max_count=0)
    with pytest.raises(ValueError):
        cx.low_order_reflections(si, 300e3, 0.1)  # nothing in range


def test_low_order_reflections_work_for_a_non_orthogonal_cell():
    r = cx.low_order_reflections(HCP, 200e3, 0.7, max_count=None)
    gn = np.linalg.norm(r.g, axis=1)
    assert np.all(gn <= 0.7 + 1e-12)
    np.testing.assert_allclose(r.d_a, 1.0 / gn, rtol=1e-12)
    keys = set(r.keys)
    assert (0, 0, 1) not in keys and (0, 0, 2) in keys  # hcp 0001 is forbidden
    assert (1, 0, 0) in keys


def test_reflections_are_read_only_and_subset_keeps_order():
    si = cx.crystal("Si")
    r = cx.low_order_reflections(si, 300e3, 0.6)
    with pytest.raises(ValueError):
        r.xi_a[0] = 1.0
    sub = r.subset([3, 1])
    assert sub.keys == [r.keys[3], r.keys[1]]
    assert sub.xi_a[0] == r.xi_a[3]
    explicit = cx.reflections_for(si, [(2, 2, 0), (2, 0, 0)], 300e3)
    assert explicit.keys == [(2, 2, 0), (2, 0, 0)]
    assert explicit.xi_a[1] == math.inf
    with pytest.raises(ValueError):
        cx.reflections_for(si, [(0, 0, 0)], 300e3)


def test_reflections_compare_by_identity_and_crystals_are_hashable():
    # Field-wise == on array fields has no single truth value; identity does.
    si = cx.crystal("Si")
    r1 = cx.low_order_reflections(si, 300e3, 0.6)
    r2 = cx.low_order_reflections(si, 300e3, 0.6)
    assert (r1 == r2) is False  # equal fields, different objects: no ValueError, not equal
    assert [r1, r2].index(r2) == 1
    assert len({r1, r2}) == 2
    # A crystal given lists still hashes like its tuple twin (diffraction caches on crystals).
    listed = cx.Crystal("Cu1", 3.615, 3.615, 3.615, 90.0, 90.0, 90.0, [[29, 0.0, 0.0, 0.0]], 0.5)
    tupled = cx.Crystal("Cu1", 3.615, 3.615, 3.615, 90.0, 90.0, 90.0, ((29, 0.0, 0.0, 0.0),), 0.5)
    assert isinstance(listed.atoms[0], tuple)
    assert listed == tupled and hash(listed) == hash(tupled)
