"""Atomic structures the kernel works on: cells, builders, vacancies, hashing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_optics.wave.structure import (
    Crystal,
    graphene,
    mos2_monolayer,
    structure_hash,
    with_vacancies,
)


def test_mos2_monolayer_unit_cell_has_two_mo_and_four_s_in_an_orthogonal_cell() -> None:
    c = mos2_monolayer()
    assert c.cell_a == pytest.approx((3.16, 3.16 * math.sqrt(3.0)))
    assert sorted(c.numbers.tolist()) == [16, 16, 16, 16, 42, 42]
    mo = c.positions_a[c.numbers == 42]
    s = c.positions_a[c.numbers == 16]
    assert np.allclose(mo[:, 2], 0.0)
    assert sorted(np.round(s[:, 2], 6).tolist()) == pytest.approx([-1.59, -1.59, 1.59, 1.59])
    # Every S column sits one bond length a/sqrt(3) from an Mo column.
    for x, y, _ in s:
        d = np.hypot(mo[:, 0] - x, mo[:, 1] - y)
        assert min(d) == pytest.approx(3.16 / math.sqrt(3.0), rel=1e-6)
    assert c.thickness_a == pytest.approx(3.18)
    assert c.area_a2 == pytest.approx(3.16 * 3.16 * math.sqrt(3.0))


def test_repeats_tile_the_cell() -> None:
    c = mos2_monolayer((3, 2))
    assert len(c.numbers) == 6 * 6
    assert c.cell_a == pytest.approx((3 * 3.16, 2 * 3.16 * math.sqrt(3.0)))
    assert np.all(c.positions_a[:, 0] >= 0.0) and np.all(c.positions_a[:, 0] < c.cell_a[0])
    assert np.all(c.positions_a[:, 1] >= 0.0) and np.all(c.positions_a[:, 1] < c.cell_a[1])


def test_graphene_is_four_carbons_per_orthogonal_cell() -> None:
    c = graphene((2, 1))
    assert len(c.numbers) == 8 and set(c.numbers.tolist()) == {6}
    assert c.thickness_a == 0.0


def test_crystal_refuses_bad_shapes() -> None:
    with pytest.raises(ValueError):
        Crystal(numbers=np.array([42]), positions_a=np.zeros((2, 3)), cell_a=(3.0, 3.0))
    with pytest.raises(ValueError):
        Crystal(numbers=np.array([42]), positions_a=np.zeros((1, 3)), cell_a=(0.0, 3.0))


def test_crystal_is_not_hashable() -> None:
    # numbers and positions_a are arrays, so there is no sane value hash; the
    # identity for cache keys is structure_hash. The frozen dataclass must not
    # quietly reinstate a generated __hash__ over the class-body None.
    assert Crystal.__hash__ is None
    with pytest.raises(TypeError):
        hash(mos2_monolayer())


def test_crystal_owns_and_freezes_its_arrays() -> None:
    numbers = np.array([42, 16])
    positions = np.array([(0.0, 0.0, 0.0), (0.0, 1.0, 1.59)])
    c = Crystal(numbers=numbers, positions_a=positions, cell_a=(3.16, 3.16))
    # The caller keeps writing to its own arrays; the Crystal does not notice.
    numbers[0] = 16
    positions[0, 2] = 9.0
    assert c.numbers.tolist() == [42, 16]
    assert c.positions_a[0, 2] == 0.0
    # And the Crystal's own arrays refuse in-place writes, so a structure_hash
    # taken as a cache key cannot go stale under it.
    with pytest.raises(ValueError):
        c.numbers[0] = 1
    with pytest.raises(ValueError):
        c.positions_a[0, 0] = 1.0


def test_vacancies_remove_whole_sulfur_columns_deterministically() -> None:
    full = mos2_monolayer((8, 5))
    a = with_vacancies(full, fraction=0.1, seed=3)
    b = with_vacancies(full, fraction=0.1, seed=3)
    assert np.array_equal(a.numbers, b.numbers) and np.allclose(a.positions_a, b.positions_a)
    removed = len(full.numbers) - len(a.numbers)
    assert removed % 2 == 0  # a column is both S atoms
    assert 0 < removed < len(full.numbers[full.numbers == 16])
    # Mo untouched; a different seed removes different columns.
    assert (a.numbers == 42).sum() == (full.numbers == 42).sum()
    c = with_vacancies(full, fraction=0.1, seed=4)
    assert not np.array_equal(a.positions_a, c.positions_a) or len(a.numbers) != len(c.numbers)
    assert with_vacancies(full, fraction=0.0, seed=3) == full


def test_structure_hash_is_stable_and_sensitive() -> None:
    h = structure_hash(mos2_monolayer((2, 2)))
    assert len(h) == 16 and h == structure_hash(mos2_monolayer((2, 2)))
    assert h != structure_hash(mos2_monolayer((2, 3)))
    assert h != structure_hash(with_vacancies(mos2_monolayer((2, 2)), 0.5, 1))
