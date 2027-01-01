"""Phases and compositions: the numbers every cross section is multiplied by."""

from __future__ import annotations

import math

import pytest

from autoacem_scene import materials as m

_AVOGADRO = 6.02214076e23


def _density(comp: m.Composition) -> dict[int, float]:
    return dict(comp)


def test_atomic_weights_cover_the_specimen_elements():
    # The contract's list: H, B, C, N, O, Si, S, Cu, Se, Mo, I, W, Au, Pb.
    for z in (1, 5, 6, 7, 8, 14, 16, 29, 34, 42, 53, 74, 79, 82):
        assert z in m.ATOMIC_WEIGHT
    # IUPAC standard atomic weights (abridged), g/mol.
    assert m.ATOMIC_WEIGHT[6] == pytest.approx(12.011)
    assert m.ATOMIC_WEIGHT[79] == pytest.approx(196.967)


def test_amorphous_carbon_per_nm_matches_the_hand_arithmetic():
    # 2.0 g/cm3 / 12.011 g/mol * N_A * 1e-24 cm3/A^3 * 10 A = 1.0028 C per A^2 per nm,
    # the number tem_optics.AMORPHOUS_CARBON holds (features_physics.AC_PER_NM "1.003").
    comp = m.composition_per_nm(2.0, "C")
    expected = 2.0 * _AVOGADRO / 12.011 * 1e-24 * 10.0
    assert comp == ((6, pytest.approx(expected, rel=1e-12)),)
    assert comp[0][1] == pytest.approx(1.0028, abs=5e-4)


def test_formula_string_and_mapping_agree_and_repeated_elements_add():
    a = m.composition_per_nm(4.16, "CH3NH3PbI3")
    b = m.composition_per_nm(4.16, {82: 1, 53: 3, 6: 1, 7: 1, 1: 6})
    assert [z for z, _ in a] == [1, 6, 7, 53, 82]
    for (za, na), (zb, nb) in zip(a, b, strict=True):
        assert za == zb and na == pytest.approx(nb, rel=1e-12)
    h = _density(a)
    assert h[1] / h[6] == pytest.approx(6.0)
    assert h[53] / h[82] == pytest.approx(3.0)


def test_graphene_layer_holds_0_3816_carbon_per_square_angstrom():
    # Contract: a = 2.46 A, 2 C per hexagonal cell -> 0.3816 C/A^2.
    g = m.phase("graphene")
    assert g.unit == "layer" and g.kind == "layered"
    assert g.composition == ((6, pytest.approx(0.3816, abs=1e-4)),)


@pytest.mark.parametrize(
    ("key", "a_a", "formula"),
    [("hBN", 2.504, {5: 1, 7: 1}), ("MoS2", 3.16, {42: 1, 16: 2}), ("WSe2", 3.28, {74: 1, 34: 2})],
)
def test_layered_phases_are_atoms_per_cell_over_cell_area(key, a_a, formula):
    # Lattice parameters from the contract; cell area sqrt(3)/2 a^2.
    area = math.sqrt(3.0) / 2.0 * a_a**2
    comp = _density(m.phase(key).composition)
    assert set(comp) == set(formula)
    for z, n in formula.items():
        assert comp[z] == pytest.approx(n / area, rel=1e-12)


@pytest.mark.parametrize(
    ("key", "density", "formula"),
    [
        ("a-C", 2.0, "C"),
        ("hydrocarbon", 1.0, "CH2"),
        ("PMMA", 1.18, "C5O2H8"),
        ("SiNx", 3.1, "Si3N4"),
        ("Si", 2.329, "Si"),
        ("Cu", 8.96, "Cu"),
        ("Au", 19.3, "Au"),
        ("ice", 0.93, "H2O"),
        ("MAPbI3", 4.16, "CH3NH3PbI3"),
        ("Pt", 21.45, "Pt"),
        ("Mo", 10.28, "Mo"),
        ("Ga", 5.91, "Ga"),
        ("SrTiO3", 5.12, "SrTiO3"),
    ],
)
def test_thickness_phases_hold_the_contract_densities(key, density, formula):
    p = m.phase(key)
    assert p.key == key and p.unit == "nm"
    assert p.composition == m.composition_per_nm(density, formula)
    # Mass per A^2 per nm back from the composition equals rho * 10 A (g/cm3 -> g/A^3).
    mass = sum(m.ATOMIC_WEIGHT[z] * n for z, n in p.composition) / _AVOGADRO
    assert mass == pytest.approx(density * 1e-24 * 10.0, rel=1e-12)


def test_every_phase_is_sorted_by_z_and_flags_are_sane():
    for key, p in m.PHASES.items():
        assert p.key == key
        zs = [z for z, _ in p.composition]
        assert zs == sorted(zs) and len(set(zs)) == len(zs)
        assert all(n > 0 for _, n in p.composition)
    assert m.phase("SiNx").insulator
    assert not m.phase("a-C").insulator and not m.phase("Au").insulator
    for key in ("graphene", "hBN", "MoS2", "WSe2"):
        assert m.phase(key).kind == "layered"


def test_unknown_phase_lists_the_known_keys():
    with pytest.raises(KeyError, match="graphene"):
        m.phase("unobtainium")


@pytest.mark.parametrize("bad", ["Xx2", "C2-H4", "", "c2", "Si0"])
def test_bad_formulas_are_errors(bad):
    with pytest.raises(ValueError):
        m.parse_formula(bad)


def test_bad_densities_and_cells_are_errors():
    with pytest.raises(ValueError):
        m.composition_per_nm(0.0, "C")
    with pytest.raises(ValueError):
        m.layer_composition(-1.0, "C2")
    with pytest.raises(ValueError):
        m.composition_per_nm(1.0, {999: 1})


def test_atoms_per_nm_is_the_number_density():
    """A deposit of known composition becomes amounts of pure phases by number density:
    Si 2.329 g/cm3 holds 4.99e22 atoms/cm3, i.e. 0.499 atoms/A^2 per nm."""
    assert m.atoms_per_nm("Si") == pytest.approx(2.329 * _AVOGADRO / 28.085 * 1e-23, rel=1e-12)
    assert m.atoms_per_nm("SrTiO3") == pytest.approx(
        5 * 5.12 * _AVOGADRO / (87.62 + 47.867 + 3 * 15.999) * 1e-23, rel=1e-12
    )
    assert m.phase("SrTiO3").insulator and not m.phase("Pt").insulator


def test_every_crystalline_thickness_phase_has_a_lattice_spacing() -> None:
    """Bend contours need lambda / d: every crystalline phase a lamella can be made of has
    its strongest low-index spacing (textbook values, 0.15-0.4 nm)."""
    from autoacem_scene.materials import LARGE_CELL_PHASES, LATTICE_D_NM, PHASES

    for key, ph in PHASES.items():
        if ph.unit == "nm" and ph.kind == "crystalline":
            assert key in LATTICE_D_NM, key
            # the frameworks (particles_on_film): up to 2 nm
            assert 0.15 < LATTICE_D_NM[key] < (2.0 if key in LARGE_CELL_PHASES else 0.4), key
    assert LATTICE_D_NM["Si"] == 0.3135 and LATTICE_D_NM["SrTiO3"] == 0.2761


def test_large_cell_phases_are_the_phases_spaced_beyond_0_4_nm() -> None:
    """``LARGE_CELL_PHASES`` names exactly the phases whose tabulated spacing lies beyond
    0.4 nm."""
    from autoacem_scene.materials import LARGE_CELL_PHASES, LATTICE_D_NM

    assert LARGE_CELL_PHASES == {k for k, d in LATTICE_D_NM.items() if d > 0.4}
