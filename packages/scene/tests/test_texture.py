"""World-anchored procedural texture: statistics, anchoring across views, LOD, speed."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene import texture as T
from autoacem_scene.types import Grid

ORIENTATIONS = [
    (0.0, False),
    (0.0, True),
    (math.pi / 2, False),
    (math.pi, True),
    (0.37, False),
    (2.1, True),
]


def _box(a: np.ndarray, k: int) -> np.ndarray:
    ny, nx = a.shape
    return a.reshape(ny // k, k, nx // k, k).mean(axis=(1, 3))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


# ---------------------------------------------------------------------------------------------
# hash
# ---------------------------------------------------------------------------------------------


def test_hash01_is_uniform_deterministic_and_broadcasts() -> None:
    ix = np.arange(-300, 300)[None, :]
    iy = np.arange(-200, 200)[:, None]
    h = T.hash01(ix, iy, 42)
    assert h.shape == (400, 600) and h.dtype == np.float64
    assert h.min() >= 0.0 and h.max() < 1.0
    assert h.mean() == pytest.approx(0.5, abs=0.005)
    assert h.var() == pytest.approx(1 / 12, rel=0.02)
    np.testing.assert_array_equal(h, T.hash01(ix, iy, 42))
    # neighbours, seeds and swapped axes are uncorrelated
    assert abs(_corr(h[:, 1:], h[:, :-1])) < 0.01
    assert abs(_corr(h[1:], h[:-1])) < 0.01
    assert abs(_corr(h, T.hash01(ix, iy, 43))) < 0.01
    sq = np.arange(300)
    a = T.hash01(sq[None, :], sq[:, None], 42)
    assert abs(_corr(a, a.T)) < 0.02  # hash(x, y) and hash(y, x) are unrelated
    # scalars and huge indices
    assert np.ndim(T.hash01(3, -5, 1)) == 0
    assert 0.0 <= float(T.hash01(2**40, -(2**40), 2**70)) < 1.0
    with pytest.raises(ValueError):
        T.hash01(0.5, 0, 1)


# ---------------------------------------------------------------------------------------------
# value noise
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("rotation", "mirror"), ORIENTATIONS)
def test_value_noise_is_zero_mean_unit_variance(rotation: float, mirror: bool) -> None:
    grid = Grid(512, 512, 10e-9, 1.3e-3, -0.7e-3, rotation, mirror)
    for seed in (1, 2, 3):
        v = T.value_noise(grid, seed, 60e-9)  # 6 px period: ~7000 cells
        assert v.dtype == np.float32 and v.shape == grid.shape
        assert abs(float(v.mean())) < 0.1
        assert float(v.std()) == pytest.approx(1.0, rel=0.1)


def test_value_noise_is_deterministic_and_independent_across_seeds_and_periods() -> None:
    grid = Grid(256, 256, 10e-9, rotation_rad=0.8)
    a = T.value_noise(grid, 5, 50e-9)
    np.testing.assert_array_equal(a, T.value_noise(grid, 5, 50e-9))
    assert abs(_corr(a, T.value_noise(grid, 6, 50e-9))) < 0.1
    assert abs(_corr(a, T.value_noise(grid, 5, 51e-9))) < 0.1


@pytest.mark.parametrize("rotation", [math.pi / 2, math.pi, 3 * math.pi / 2])
def test_value_noise_paths_agree_on_the_same_world_points(rotation: float) -> None:
    # quarter turns share pixel centres with the unrotated view, and take other code paths
    base = Grid(96, 96, 10e-9, center_x_m=2e-7)
    turned = Grid(96, 96, 10e-9, center_x_m=2e-7, rotation_rad=rotation, mirror=True)
    a = T.value_noise(base, 1, 55e-9)
    b = T.value_noise(turned, 1, 55e-9)
    jj, ii = np.meshgrid(np.arange(96) + 0.5, np.arange(96) + 0.5)
    c, r = base.world_to_pixel(*turned.pixel_to_world(jj, ii))
    np.testing.assert_allclose(a[np.floor(r).astype(int), np.floor(c).astype(int)], b, atol=1e-5)
    # a rotation off the quarter turns goes through the per-pixel gather: compare the same
    # world points evaluated through a quarter-turn view
    tilted = Grid(96, 96, 10e-9, center_x_m=2e-7, rotation_rad=rotation + 1e-7)
    exact = Grid(96, 96, 10e-9, center_x_m=2e-7, rotation_rad=rotation)
    np.testing.assert_allclose(
        T.value_noise(tilted, 1, 55e-9), T.value_noise(exact, 1, 55e-9), atol=1e-3
    )


@pytest.mark.parametrize("rotation", [0.0, 0.45])
def test_subpixel_period_hashes_nodes_directly_with_the_same_values(rotation: float) -> None:
    # a 0.4 px period would need a node table 6x the image: it hashes per pixel instead.
    # Every fifth pixel centre of a 5x finer view (where the period is 2 px, so a table is
    # used) is a pixel centre of the coarse view.
    coarse = Grid(64, 64, 10e-9, center_x_m=7e-5, rotation_rad=rotation, mirror=True)
    fine = Grid(320, 320, 2e-9, center_x_m=7e-5, rotation_rad=rotation, mirror=True)
    vc = T.value_noise(coarse, 3, 4e-9)
    vf = T.value_noise(fine, 3, 4e-9)
    assert vc.dtype == np.float32 and vc.shape == coarse.shape
    # (float32 lattice coordinates reach ~160 cells here: ~1e-4 of rounding is expected)
    np.testing.assert_allclose(vc, vf[2::5, 2::5], atol=5e-4)
    assert float(vc.std()) == pytest.approx(1.0, rel=0.15)


def test_shifted_views_agree_on_their_overlap() -> None:
    a = Grid(128, 128, 20e-9, center_x_m=1e-3, center_y_m=1e-3, rotation_rad=0.6)
    # the same view moved by (40, -24) of its own pixels
    du, dv = 40 * 20e-9, -24 * 20e-9
    c, s = math.cos(0.6), math.sin(0.6)
    b = Grid(128, 128, 20e-9, 1e-3 + c * du - s * dv, 1e-3 + s * du + c * dv, 0.6)
    fa, _ = T.fbm(a, 9, [80e-9, 300e-9], [0.5, 1.0])
    fb, _ = T.fbm(b, 9, [80e-9, 300e-9], [0.5, 1.0])
    # A[i, j] and B[i + 24, j - 40] are the same world point
    np.testing.assert_allclose(fa[0:104, 40:128], fb[24:128, 0:88], atol=1e-4)


@pytest.mark.parametrize(("rotation", "mirror"), [(0.0, False), (0.9, True), (math.pi / 2, True)])
def test_zoomed_views_agree_after_area_averaging(rotation: float, mirror: bool) -> None:
    # A coarse view (40 nm px) and a fine view (10 nm px) of the same place: the fine view,
    # box-averaged 4 x 4, matches the coarse view's central quarter. Octaves are those both
    # draw: >= 2 coarse px and <= 4 x the fine field.
    cx, cy = 0.4e-3, -1.1e-3
    coarse = Grid(512, 512, 40e-9, cx, cy, rotation, mirror)
    fine = Grid(512, 512, 10e-9, cx, cy, rotation, mirror)
    periods, weights = [160e-9, 320e-9, 640e-9, 1.28e-6], [0.3, 0.5, 0.8, 1.0]
    fc, _ = T.fbm(coarse, 11, periods, weights)
    ff, _ = T.fbm(fine, 11, periods, weights)
    assert _corr(fc[192:320, 192:320], _box(ff, 4)) > 0.95
    # one octave at a time, including the finest one the coarse view draws (2 coarse px)
    for period in (80e-9, 160e-9, 1.28e-6):
        vc = T.value_noise(coarse, 11, period)[192:320, 192:320]
        vf = _box(T.value_noise(fine, 11, period), 4)
        assert _corr(vc, vf) > 0.95


# ---------------------------------------------------------------------------------------------
# fbm level of detail
# ---------------------------------------------------------------------------------------------


def test_fbm_draws_only_the_octaves_the_view_can_show() -> None:
    grid = Grid(256, 256, 10e-9, rotation_rad=0.3)
    fov = grid.fov_x_m
    keep = [40e-9, 400e-9]
    fine = [5e-9, 15e-9]  # below 2 px
    coarse = [4.5 * fov]  # above 4 fields
    base, res0 = T.fbm(grid, 3, keep, [1.0, 0.5])
    assert res0 == 0.0
    field, res = T.fbm(grid, 3, keep + fine + coarse, [1.0, 0.5, 0.3, 0.2, 2.0])
    np.testing.assert_allclose(field, base, atol=1e-6)
    expect = math.sqrt(0.3**2 * T.box_variance_factor(0.5) + 0.2**2 * T.box_variance_factor(1.5))
    assert res == pytest.approx(expect)
    assert 0.0 < res < math.hypot(0.3, 0.2)
    # the weighted sum
    sum2 = T.value_noise(grid, 3, 40e-9) + 0.5 * T.value_noise(grid, 3, 400e-9)
    np.testing.assert_allclose(base, sum2, atol=1e-5)
    with pytest.raises(ValueError):
        T.fbm(grid, 3, [1e-8], [1.0, 2.0])


@pytest.mark.parametrize("period_px", [0.5, 1.0, 1.5])
def test_residual_std_matches_the_area_averaged_octave(period_px: float) -> None:
    # draw the unresolved octave on an 8x finer grid and box it into the coarse pixels
    coarse = Grid(128, 128, 32e-9, center_x_m=5e-6)
    fine = Grid(1024, 1024, 4e-9, center_x_m=5e-6)
    period = period_px * coarse.pixel_m
    _, res = T.fbm(coarse, 21, [period], [1.0])
    stds = [float(_box(T.value_noise(fine, s, period), 8).std()) for s in (21, 22, 23)]
    assert res == pytest.approx(float(np.mean(stds)), rel=0.15)


def test_box_variance_factor_limits() -> None:
    assert T.box_variance_factor(1e4) == pytest.approx(1.0, abs=1e-4)
    assert T.box_variance_factor(0.05) < 0.05
    vals = [T.box_variance_factor(p) for p in (0.25, 0.5, 1.0, 2.0, 4.0)]
    assert all(b > a for a, b in itertools.pairwise(vals))


@pytest.mark.slow
@pytest.mark.parametrize("rotation", [0.0, 0.37])
def test_fbm_speed_three_octaves_at_1024(rotation: float) -> None:
    grid = Grid(1024, 1024, 10e-9, center_x_m=1e-3, rotation_rad=rotation)
    periods, weights = [25e-9, 80e-9, 400e-9], [0.3, 0.6, 1.0]
    T.fbm(grid, 1, periods, weights)
    clock = Clock()
    ms = 1e3 * float(np.median([clock.time(T.fbm, grid, 1, periods, weights) for _ in range(5)]))
    bound = {0.0: 7.6, 0.37: 29.0}[rotation]  # twice the median at rest
    clock.check(ms, bound, f"fbm, three octaves at 1024^2, rotation {rotation}")


# ---------------------------------------------------------------------------------------------
# grains
# ---------------------------------------------------------------------------------------------


def _brute_force_grains(grid: Grid, seed: int, grain_m: float) -> np.ndarray:
    """Nearest jittered point over a 5 x 5 cell neighbourhood, by the definition."""
    key = T._lattice_key(seed, grain_m, 0x6EA1)
    ox, oy = T._unit(key, 1), T._unit(key, 2)
    jj, ii = np.meshgrid(np.arange(grid.nx) + 0.5, np.arange(grid.ny) + 0.5)
    x, y = grid.pixel_to_world(jj, ii)
    gx = x / grain_m + ox
    gy = y / grain_m + oy
    cx, cy = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    best = np.full(grid.shape, np.inf)
    best_id = np.zeros(grid.shape, dtype=np.int64)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            kx, ky = cx + dx, cy + dy
            px = kx + 0.25 + 0.5 * T._hash01_f32(kx, ky, key ^ 0x1).astype(np.float64)
            py = ky + 0.25 + 0.5 * T._hash01_f32(kx, ky, key ^ 0x2).astype(np.float64)
            d2 = (px - gx) ** 2 + (py - gy) ** 2
            closer = d2 < best
            best = np.where(closer, d2, best)
            ident = (T._hash_u64(kx, ky, key ^ 0x4) >> np.uint64(33)).astype(np.int64)
            best_id = np.where(closer, ident, best_id)
    return best_id


@pytest.mark.parametrize(("rotation", "mirror"), [(0.0, False), (0.7, True), (math.pi / 2, False)])
def test_grain_field_is_the_nearest_point_voronoi(rotation: float, mirror: bool) -> None:
    grid = Grid(160, 120, 10e-9, center_x_m=-3e-4, rotation_rad=rotation, mirror=mirror)
    factor, ids = T.grain_field(grid, 4, 70e-9)
    assert factor.dtype == np.float32 and ids.dtype == np.int32
    assert factor.min() >= 0.0 and factor.max() < 1.0 and ids.min() >= 0
    ref = _brute_force_grains(grid, 4, 70e-9)
    # four candidates give the exact nearest point, except for float32 ties on cell borders
    assert np.mean(ids == ref) > 0.999
    # one factor per grain
    order = np.argsort(ids, axis=None)
    sid, sf = ids.ravel()[order], factor.ravel()[order]
    same = sid[1:] == sid[:-1]
    assert np.all(sf[1:][same] == sf[:-1][same])


def test_grain_field_statistics_anchoring_and_lod() -> None:
    grid = Grid(512, 512, 10e-9, rotation_rad=0.2)
    factor, ids = T.grain_field(grid, 8, 50e-9)
    per_grain = {}
    for i, f in zip(ids.ravel()[::7], factor.ravel()[::7], strict=True):
        per_grain[int(i)] = float(f)
    assert len(per_grain) > 2000
    assert np.mean(list(per_grain.values())) == pytest.approx(0.5, abs=0.03)
    # the same world point has the same grain in a view three times as fine (whose every
    # third pixel centre is a coarse pixel centre)
    coarse = Grid(384, 384, 15e-9, center_y_m=2e-4, rotation_rad=0.2)
    fine = Grid(384, 384, 5e-9, center_y_m=2e-4, rotation_rad=0.2)
    _, ids_c = T.grain_field(coarse, 8, 50e-9)
    _, ids_f = T.grain_field(fine, 8, 50e-9)
    assert np.mean(ids_f[1::3, 1::3] == ids_c[128:256, 128:256]) > 0.999
    # grains below 2 px: the mean factor and no ids
    f2, i2 = T.grain_field(grid, 8, 15e-9)
    assert np.all(f2 == 0.5) and np.all(i2 == -1)


# ---------------------------------------------------------------------------------------------
# bend contours
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("width_frac", [0.05, 0.15, 0.4])
def test_bend_contours_cover_their_area_fraction(width_frac: float) -> None:
    grid = Grid(1024, 1024, 20e-9, center_x_m=2e-4, rotation_rad=0.5, mirror=True)
    means = []
    for seed in range(4):
        b = T.bend_contours(grid, seed, 1.5e-6, width_frac)
        assert b.dtype == np.float32 and b.shape == grid.shape
        assert b.min() >= 0.0 and b.max() <= 1.0
        means.append(float(b.mean()))
    assert np.mean(means) == pytest.approx(width_frac, rel=0.2)


def test_bend_contours_are_thin_world_anchored_and_unresolved_when_fine() -> None:
    grid = Grid(256, 256, 20e-9, rotation_rad=0.3)
    b = T.bend_contours(grid, 2, 2e-6, 0.08)
    np.testing.assert_array_equal(b, T.bend_contours(grid, 2, 2e-6, 0.08))
    assert b.max() > 0.9
    assert np.mean(b > 0.0) < 0.3
    # the same place in a shifted view
    du = 64 * 20e-9
    c, s = math.cos(0.3), math.sin(0.3)
    moved = Grid(256, 256, 20e-9, c * du, s * du, rotation_rad=0.3)
    bm = T.bend_contours(moved, 2, 2e-6, 0.08)
    # (gradients use neighbours, so skip the shared edge column)
    np.testing.assert_allclose(b[:, 65:255], bm[:, 1:191], atol=1e-4)
    # a field finer than 2 px is not resolved: the mean everywhere
    flat = T.bend_contours(grid, 2, 30e-9, 0.08)
    assert np.all(flat == np.float32(0.08))
    with pytest.raises(ValueError):
        T.bend_contours(grid, 2, 2e-6, 0.7)


# ---------------------------------------------------------------------------------------------
# cellular networks (lacey carbon)
# ---------------------------------------------------------------------------------------------


def test_cell_network_is_a_world_anchored_net_of_strands() -> None:
    cell, width = 2e-6, 80e-9
    g = Grid(400, 300, 20e-9, 3e-6, -2e-6, 0.0)
    c = T.cell_network(g, 4, cell, width, 0.3, 0.2)
    assert c.dtype == np.float32 and c.shape == g.shape
    assert 0.0 <= c.min() and c.max() <= 1.0
    assert 0.02 < c.mean() < 0.2 and (c > 0.99).mean() > 0.01  # strands 4 px across
    assert (c == 0.0).mean() > 0.75  # wide openings
    # world-anchored: a shifted view agrees on its overlap
    s = T.cell_network(Grid(400, 300, 20e-9, 3e-6 + 100 * 20e-9, -2e-6, 0.0), 4, cell, width,
                       0.3, 0.2)  # fmt: skip
    np.testing.assert_allclose(c[:, 100:], s[:, :300], atol=2e-4)  # float32 local frames
    # the point form agrees: pixel centres in the middle of a strand are close to it
    rows, cols = np.nonzero(c > 0.99)
    x, y = g.pixel_to_world(cols + 0.5, rows + 0.5)
    d = T.cell_network_distance(x, y, 4, cell)
    assert np.median(d) < width


def test_cell_network_breaks_and_widths_and_lod() -> None:
    g = Grid(512, 512, 30e-9, 0.0, 0.0, 0.4)
    full = T.cell_network(g, 9, 2e-6, 100e-9)
    broken = T.cell_network(g, 9, 2e-6, 100e-9, break_fraction=0.5)
    assert broken.mean() == pytest.approx(0.5 * full.mean(), rel=0.25)
    thin = T.cell_network(g, 9, 2e-6, 50e-9)
    assert thin.mean() == pytest.approx(0.5 * full.mean(), rel=0.15)
    # unresolved cells (under 1.5 px): the measured mean, the same as resolved views
    coarse = T.cell_network(Grid(32, 32, 2e-6, 0.0, 0.0), 9, 2e-6, 100e-9)
    assert float(np.ptp(coarse)) == 0.0
    assert float(coarse.mean()) == pytest.approx(float(full.mean()), rel=0.2)


# ---------------------------------------------------------------------------------------------
# the nearest-seed search without masked copies
# ---------------------------------------------------------------------------------------------


def _two_nearest_masked(
    x: np.ndarray, y: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, nb: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The search with masked copies: the reference."""
    fx = np.floor(x)
    fy = np.floor(y)
    gx = x - fx
    gy = y - fy
    k0 = fy.astype(np.intp) * nb + fx.astype(np.intp)
    tx, ty = table_x.ravel(), table_y.ravel()
    d1 = np.full(x.shape, np.inf, dtype=np.float32)
    d2 = np.full(x.shape, np.inf, dtype=np.float32)
    i1 = np.zeros(x.shape, dtype=np.intp)
    i2 = np.zeros(x.shape, dtype=np.intp)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            kk = k0 + (oy * nb + ox)
            dx = tx[kk] - gx
            dx += np.float32(ox)
            dy = ty[kk] - gy
            dy += np.float32(oy)
            dx *= dx
            dy *= dy
            dx += dy
            c1 = dx < d1
            c2 = dx < d2
            np.copyto(d2, d1, where=c1)
            np.copyto(i2, i1, where=c1)
            c2 &= ~c1
            np.copyto(d2, dx, where=c2)
            np.copyto(i2, kk, where=c2)
            np.copyto(d1, dx, where=c1)
            np.copyto(i1, kk, where=c1)
    return d1, d2, i1, i2


@pytest.mark.parametrize(("rotation", "mirror"), ORIENTATIONS)
def test_the_nearest_seed_search_matches_the_masked_reference(rotation: float, mirror: bool) -> None:
    for cell_px in (1.6, 4.0, 25.0):
        g = Grid(300, 200, 50e-9, 2e-6, -1e-6, rotation, mirror)
        cell = cell_px * g.pixel_m
        key = T._lattice_key(5, cell, T._NET_SALT)
        frame = T._Frame(g, cell, key, lo=1.0)
        tx, ty = T._network_tables(frame, key)
        x, y = frame.local()
        x, y = (np.ascontiguousarray(a, dtype=np.float32) for a in np.broadcast_arrays(x, y))
        got = T._two_nearest(x, y, tx, ty, frame.nbx)
        want = _two_nearest_masked(x, y, tx, ty, frame.nbx)
        for a, b in zip(got, want, strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)


def test_the_nearest_seed_search_breaks_ties_as_before() -> None:
    """Seeds at the cell centres: corners and edge midpoints are equally far from two or
    four of them, and the earlier neighbour (row by row) stays the nearer."""
    table = np.full((5, 5), 0.5, dtype=np.float32)
    v = np.array([2.0, 2.5, 2.25, 1.0 + 1e-3, 3.0 - 1e-3], dtype=np.float32)
    x, y = (np.ascontiguousarray(a) for a in np.meshgrid(v, v))
    got = T._two_nearest(x, y, table, table, 5)
    want = _two_nearest_masked(x, y, table, table, 5)
    assert np.any(got[0] == got[1])  # ties present
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b)
