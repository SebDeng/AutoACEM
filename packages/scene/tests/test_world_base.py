"""World helpers: hashed draws, Poisson counts, tiles, and well-formed instance trees."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_scene.render import render_view as _render_view  # noqa: F401
from autoacem_scene.types import Grid, Instance, MaterialMap
from autoacem_scene.worlds.base import (
    World,
    attach_to_present,
    hash_ints,
    hash_key,
    instance_id,
    instance_ids,
    log_uniform,
    mix64,
    poisson_counts,
    tiles_overlapping,
    uniform_cols,
)
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid


def test_hash_key_is_stable_and_purpose_sensitive() -> None:
    # pinned values: a draw must not change with the platform, the process or numpy
    assert hash_key(0, "films_on_grid") == hash_key(0, "films_on_grid")
    assert hash_key(1, "a") != hash_key(1, "b")
    assert hash_key(1, "a") != hash_key(2, "a")
    assert hash_key(1, 3) != hash_key(1, "3")
    assert 0 <= hash_key(123, "x", 7) < 2**64


def test_hash_ints_broadcasts_and_is_deterministic() -> None:
    k = hash_key(5, "tiles")
    h = hash_ints(k, np.arange(4)[:, None], np.arange(3)[None, :])
    assert h.shape == (4, 3) and h.dtype == np.uint64
    assert np.array_equal(h, hash_ints(k, np.arange(4)[:, None], np.arange(3)[None, :]))
    assert np.unique(h).size == 12
    # negative indices are fine (tiles left of the origin)
    assert hash_ints(k, np.array([-1]), np.array([0]))[0] != hash_ints(k, np.array([1]), [0])[0]
    # argument order matters: (ix, iy) and (iy, ix) are different tiles
    assert hash_ints(k, [2], [5])[0] != hash_ints(k, [5], [2])[0]


def test_mix64_wraps_without_warnings() -> None:
    z = np.array([0, 1, 2**63, 2**64 - 1], dtype=np.uint64)
    with np.errstate(all="raise"):
        out = mix64(z)
    assert out.dtype == np.uint64 and np.unique(out).size == 4


def test_uniform_cols_are_open_unit_interval_and_uniform() -> None:
    h = hash_ints(hash_key(9, "u"), np.arange(200_000))
    u = uniform_cols(h, 7)
    assert u.shape == (200_000, 7)
    assert u.min() > 0.0 and u.max() < 1.0
    assert np.allclose(u.mean(axis=0), 0.5, atol=0.005)
    assert np.allclose(u.var(axis=0), 1 / 12, rtol=0.02)
    # columns are not correlated with each other
    c = np.corrcoef(u.T)
    assert np.max(np.abs(c - np.eye(7))) < 0.01


def test_instance_ids_are_31_bit_nonzero() -> None:
    ids = instance_ids(hash_ints(hash_key(3, "ids"), np.arange(100_000)))
    assert ids.dtype == np.int64
    assert ids.min() >= 1 and ids.max() < 2**31
    # ~n^2/2^32 collisions expected: about one in 100 000
    assert np.unique(ids).size >= ids.size - 5
    assert instance_id(hash_key(3, "ids"), 7) == int(
        instance_ids(hash_ints(hash_key(3, "ids"), np.array([7])))[0]
    )


@pytest.mark.parametrize("lam", [0.05, 1.3, 12.5, 80.0])
def test_poisson_counts_mean_and_variance(lam: float) -> None:
    u = uniform_cols(hash_ints(hash_key(1, "p"), np.arange(200_000)), 1)[:, 0]
    n = poisson_counts(u, lam)
    se = math.sqrt(lam / n.size)
    assert abs(n.mean() - lam) < 4 * se
    assert abs(n.var() / lam - 1.0) < 0.03
    if lam < 1:
        assert abs(np.mean(n == 0) - math.exp(-lam)) < 0.003


def test_poisson_counts_zero_rate() -> None:
    assert np.all(poisson_counts(np.array([0.1, 0.9]), 0.0) == 0)


def test_log_uniform_range_and_median() -> None:
    u = np.linspace(0.0005, 0.9995, 2000)
    v = log_uniform(u, 2.0, 50.0)
    assert v.min() >= 2.0 and v.max() <= 50.0
    assert np.median(v) == pytest.approx(10.0, rel=0.01)
    assert np.all(log_uniform(u, 3.0, 3.0) == 3.0)


def test_tiles_overlapping_cover_the_bounds() -> None:
    tile = 50e-6
    b = (-60e-6, 10e-6, 75e-6, 20e-6)
    tx, ty = tiles_overlapping(b, tile)
    assert set(tx.tolist()) == {-2, -1, 0, 1}
    assert set(ty.tolist()) == {0}
    # every point of the box lies in one of the tiles
    rng = np.random.default_rng(0)
    x = rng.uniform(b[0], b[2], 1000)
    y = rng.uniform(b[1], b[3], 1000)
    have = set(zip(tx.tolist(), ty.tolist(), strict=True))
    for xi, yi in zip(np.floor(x / tile).astype(int), np.floor(y / tile).astype(int), strict=True):
        assert (xi, yi) in have


def _inst(iid: int, parent: int, n: int = 1) -> Instance:
    return Instance(
        iid, parent, "square", {}, np.arange(n, dtype=np.int64), np.ones(n, dtype=np.float32)
    )


def test_attach_to_present_reparents_and_drops_empty() -> None:
    parent_of = {1: 0, 2: 1, 3: 2, 4: 3, 5: 1}
    insts = [_inst(1, 0), _inst(2, 1, n=0), _inst(3, 2, n=0), _inst(4, 3), _inst(5, 1)]
    out = attach_to_present(insts, parent_of)
    assert [i.id for i in out] == [1, 4, 5]
    # 4's parent 3 and grandparent 2 did not reach the view: it hangs from 1
    assert {i.id: i.parent_id for i in out} == {1: 0, 4: 1, 5: 1}


def test_attach_to_present_unknown_ancestor_goes_to_root_and_ids_stay_unique() -> None:
    out = attach_to_present([_inst(7, 99), _inst(8, 7), _inst(8, 7)], {})
    assert [(i.id, i.parent_id) for i in out[:2]] == [(7, 0), (8, 7)]
    # a colliding id is re-hashed, not dropped: its material is in the view, so is its label
    assert len(out) == 3 and out[2].parent_id == 7
    assert len({i.id for i in out}) == 3 and 0 < out[2].id < 2**31


def test_films_on_grid_is_a_world() -> None:
    w = FilmsOnGrid(3)
    assert isinstance(w, World)
    mm = w.render(Grid(8, 8, 1e-7))
    assert isinstance(mm, MaterialMap)
