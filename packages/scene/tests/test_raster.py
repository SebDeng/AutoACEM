"""Area-averaged rasterisation: coverage against supersampled truth, line masses, conservation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene import raster as R
from autoacem_scene.types import Grid

GRIDS = {
    "axis": Grid(64, 48, 10e-9),
    "rotated-mirrored": Grid(
        64, 48, 10e-9, center_x_m=3e-8, center_y_m=-2e-8, rotation_rad=0.4, mirror=True
    ),
    "quarter-turn": Grid(48, 64, 10e-9, center_x_m=-1e-8, rotation_rad=math.pi / 2),
}


def _dense(grid: Grid, pixels: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.zeros(grid.shape, dtype=np.float64)
    R.accumulate(out, pixels, values)
    return out


def _inside_polygon(x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    inside = np.zeros(x.shape, dtype=bool)
    n = vx.size
    for k in range(n):
        x0, y0, x1, y1 = vx[k], vy[k], vx[(k + 1) % n], vy[(k + 1) % n]
        crosses = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (x < xint)
    return inside


def _supersampled(grid: Grid, inside, ss: int = 16) -> np.ndarray:
    """Reference coverage: the fraction of ss x ss sub-samples per pixel inside the shape."""
    o = (np.arange(ss) + 0.5) / ss
    jj, ii = np.meshgrid(np.arange(grid.nx, dtype=float), np.arange(grid.ny, dtype=float))
    acc = np.zeros(grid.shape)
    for a in o:
        for b in o:
            x, y = grid.pixel_to_world(jj + a, ii + b)
            acc += inside(x, y)
    return acc / ss**2


def _star(rng: np.random.Generator, cx: float, cy: float, r0: float, r1: float, k: int):
    ang = np.sort(rng.uniform(0.0, 2.0 * math.pi, k))
    rad = rng.uniform(r0, r1, k)
    return cx + rad * np.cos(ang), cy + rad * np.sin(ang)


def _shoelace(vx: np.ndarray, vy: np.ndarray) -> float:
    return 0.5 * abs(float(np.dot(vx, np.roll(vy, -1)) - np.dot(vy, np.roll(vx, -1))))


# ---------------------------------------------------------------------------------------------
# polygons
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(GRIDS))
def test_polygon_coverage_matches_supersampled_reference(name: str) -> None:
    grid = GRIDS[name]
    rng = np.random.default_rng(1)
    for _ in range(4):
        cx, cy = grid.pixel_to_world(rng.uniform(20, 28), rng.uniform(20, 28))
        vx, vy = _star(rng, float(cx), float(cy), 40e-9, 200e-9, 11)
        pix, cov = R.polygon_coverage(grid, np.c_[vx, vy])
        assert pix.dtype == np.int64 and cov.dtype == np.float32
        assert np.all((cov > 0) & (cov <= 1)) and np.unique(pix).size == pix.size
        got = _dense(grid, pix, cov)
        ref = _supersampled(grid, lambda x, y, vx=vx, vy=vy: _inside_polygon(x, y, vx, vy))
        edge = (ref > 0) & (ref < 1)
        assert np.abs(got - ref)[edge].mean() <= 0.05
        assert np.abs(got - ref).max() <= 0.05
        inside = _inside_polygon(
            *grid.pixel_to_world(*np.meshgrid(np.arange(grid.nx) + 0.5, np.arange(grid.ny) + 0.5)),
            vx,
            vy,
        )
        if np.all(inside[[0, -1], :] == 0) and np.all(inside[:, [0, -1]] == 0):
            area_px = _shoelace(vx, vy) / grid.pixel_m**2
            assert got.sum() == pytest.approx(area_px, rel=1e-6)


def test_polygon_coverage_is_exact_area_for_shapes_of_three_pixels_and_more() -> None:
    grid = GRIDS["rotated-mirrored"]
    rng = np.random.default_rng(2)
    for size_px in (1.8, 3.0, 6.0, 15.0):
        cx, cy = grid.pixel_to_world(32.3, 23.7)
        vx, vy = _star(rng, float(cx), float(cy), 0.6 * size_px * 1e-8, size_px * 1e-8, 7)
        _, cov = R.polygon_coverage(grid, np.c_[vx, vy])
        area_px = _shoelace(vx, vy) / grid.pixel_m**2
        assert cov.astype(np.float64).sum() == pytest.approx(area_px, rel=1e-5)
        if area_px >= 3.0:
            assert abs(cov.sum() / area_px - 1.0) < 0.01


def test_subpixel_polygons_conserve_area() -> None:
    grid = GRIDS["rotated-mirrored"]
    rng = np.random.default_rng(3)
    for _ in range(50):
        cx, cy = grid.pixel_to_world(rng.uniform(2, 60), rng.uniform(2, 44))
        r = rng.uniform(0.02, 0.6) * grid.pixel_m
        vx, vy = _star(rng, float(cx), float(cy), 0.3 * r, r, int(rng.integers(3, 7)))
        pix, cov = R.polygon_coverage(grid, np.c_[vx, vy])
        area_px = _shoelace(vx, vy) / grid.pixel_m**2
        assert abs(cov.astype(np.float64).sum() - area_px) <= 1e-3 * area_px + 1e-9
        assert pix.size <= 4 or area_px > 0.25


def test_polygon_much_larger_than_the_view() -> None:
    grid = GRIDS["rotated-mirrored"]
    big = 1e-3
    pix, cov = R.polygon_coverage(grid, [[-big, -big], [big, -big], [big, big], [-big, big]])
    assert pix.size == grid.nx * grid.ny
    assert np.all(cov == 1.0)
    # a huge triangle whose edge crosses the view: compare with the supersampled truth
    p0 = np.array([grid.center_x_m + 7e-9, grid.center_y_m - 5e-9])
    d = np.array([math.cos(1.0), math.sin(1.0)])
    n = np.array([-d[1], d[0]])
    tri = np.array([p0 - big * d, p0 + big * d, p0 - big * n])
    pix, cov = R.polygon_coverage(grid, tri)
    ref = _supersampled(grid, lambda x, y: _inside_polygon(x, y, tri[:, 0], tri[:, 1]))
    got = _dense(grid, pix, cov)
    edge = (ref > 0) & (ref < 1)
    assert edge.any() and np.abs(got - ref)[edge].mean() <= 0.05
    assert np.abs(got - ref).max() <= 0.05
    assert pix.max() < grid.nx * grid.ny and pix.min() >= 0


def test_polygon_outside_the_view_and_degenerate_polygons_are_empty() -> None:
    grid = GRIDS["axis"]
    far = [[1e-3, 1e-3], [1.1e-3, 1e-3], [1.1e-3, 1.1e-3]]
    assert R.polygon_coverage(grid, far)[0].size == 0
    assert R.polygon_coverage(grid, [[0.0, 0.0], [1e-8, 0.0]])[0].size == 0
    line = [[0.0, 0.0], [1e-7, 1e-7], [2e-7, 2e-7]]
    assert R.polygon_coverage(grid, line)[0].size == 0


def test_polygon_orientation_does_not_matter() -> None:
    grid = GRIDS["rotated-mirrored"]
    vx, vy = _star(np.random.default_rng(4), 0.0, 0.0, 50e-9, 150e-9, 9)
    a = _dense(grid, *R.polygon_coverage(grid, np.c_[vx, vy]))
    b = _dense(grid, *R.polygon_coverage(grid, np.c_[vx[::-1], vy[::-1]]))
    np.testing.assert_allclose(a, b, atol=1e-6)


# ---------------------------------------------------------------------------------------------
# discs
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(GRIDS))
@pytest.mark.parametrize("r_px", [0.7, 1.5, 3.3, 12.0])
def test_disc_coverage_matches_supersampled_reference(name: str, r_px: float) -> None:
    grid = GRIDS[name]
    cx, cy = (float(v) for v in grid.pixel_to_world(23.37, 21.81))
    r = r_px * grid.pixel_m
    pix, cov = R.disc_coverage(grid, cx, cy, r)
    got = _dense(grid, pix, cov)
    ref = _supersampled(grid, lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < r * r)
    edge = (ref > 0) & (ref < 1)
    assert np.abs(got - ref)[edge].mean() <= 0.05
    assert got.sum() == pytest.approx(math.pi * r_px**2, rel=1e-6)
    if r_px >= 3.0:
        assert np.abs(got - ref).max() <= 0.05


def test_subpixel_discs_conserve_area() -> None:
    grid = GRIDS["rotated-mirrored"]
    rng = np.random.default_rng(5)
    for r_px in rng.uniform(0.01, 0.95, 40):
        cx, cy = grid.pixel_to_world(rng.uniform(3, 60), rng.uniform(3, 44))
        _, cov = R.disc_coverage(grid, float(cx), float(cy), r_px * grid.pixel_m)
        area = math.pi * r_px**2
        assert abs(cov.astype(np.float64).sum() - area) <= 1e-3 * area
        assert np.all(cov <= 1.0)


def test_disc_much_larger_than_the_view() -> None:
    grid = GRIDS["rotated-mirrored"]
    # covers the whole view
    pix, cov = R.disc_coverage(grid, 0.0, 0.0, 1e-3)
    assert pix.size == grid.nx * grid.ny and np.all(cov == 1.0)
    # misses it
    assert R.disc_coverage(grid, 2e-3, 0.0, 1e-3)[0].size == 0
    # a 2 mm disc (a million pixels across) whose rim crosses the view
    cx, cy, r = -1.0e-3, 2e-8, 1.0e-3 + 1.2e-7
    pix, cov = R.disc_coverage(grid, cx, cy, r)
    got = _dense(grid, pix, cov)
    ref = _supersampled(grid, lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < r * r)
    edge = (ref > 0) & (ref < 1)
    assert edge.sum() > 20
    assert np.abs(got - ref)[edge].mean() <= 0.05
    assert np.abs(got - ref).max() <= 0.05


def test_discs_coverage_agrees_with_single_discs_and_clips_overlaps() -> None:
    grid = GRIDS["rotated-mirrored"]
    rng = np.random.default_rng(6)
    # well-separated discs of every regime: splatted, polygon, partly outside, huge
    centres_px = [(5.2, 6.1), (20.4, 9.9), (40.7, 12.2), (55.5, 30.3), (12.0, 40.1), (-3.0, 20.0)]
    radii_px = [0.3, 1.2, 4.5, 2.0, 0.45, 6.0]
    xs, ys = grid.pixel_to_world(*np.array(centres_px).T)
    rs = np.array(radii_px) * grid.pixel_m
    dense = R.discs_coverage(grid, xs, ys, rs)
    assert dense.dtype == np.float32 and dense.shape == grid.shape
    singles = sum(
        _dense(grid, *R.disc_coverage(grid, float(x), float(y), float(r)))
        for x, y, r in zip(xs, ys, rs, strict=True)
    )
    np.testing.assert_allclose(dense, singles, atol=2e-6)
    # a huge disc through the view, alongside the small ones
    big = R.discs_coverage(grid, [-1.0e-3], [0.0], [1.0e-3 + 1e-7])
    np.testing.assert_allclose(
        big, _dense(grid, *R.disc_coverage(grid, -1.0e-3, 0.0, 1.0e-3 + 1e-7)), atol=2e-6
    )
    # overlapping discs clip at 1 and their union lies between the larger one and the sum
    cx, cy = grid.pixel_to_world(np.array([30.0, 33.0]), np.array([24.0, 24.0]))
    both = R.discs_coverage(grid, cx, cy, 5 * grid.pixel_m)
    assert both.max() == pytest.approx(1.0)
    assert both.max() <= 1.0
    one = math.pi * 25
    assert one < both.sum() < 2 * one
    # many random sub-pixel holes conserve area when they do not overlap a pixel's capacity
    n = 300
    hx, hy = grid.pixel_to_world(rng.uniform(1, 63, n), rng.uniform(1, 47, n))
    hr = rng.uniform(0.05, 0.2, n)
    holes = R.discs_coverage(grid, hx, hy, hr * grid.pixel_m)
    assert holes.astype(np.float64).sum() == pytest.approx(np.sum(math.pi * hr**2), rel=1e-5)


@pytest.mark.slow
def test_discs_coverage_speed_5000_discs_at_512() -> None:
    grid = Grid(512, 512, 3e-3 / 512)
    rng = np.random.default_rng(7)
    cx = rng.uniform(-1.5e-3, 1.5e-3, 5000)
    cy = rng.uniform(-1.5e-3, 1.5e-3, 5000)
    clock = Clock()
    # twice the median measured at rest on a laptop (0.38 and 8.5 ms; the target 15 ms)
    for r_px, bound in ((0.2, 0.8), (2.0, 17.0)):
        r = np.full(5000, r_px * grid.pixel_m)
        R.discs_coverage(grid, cx, cy, r)
        times = [clock.time(R.discs_coverage, grid, cx, cy, r) for _ in range(7)]
        ms = 1e3 * float(np.median(times))
        clock.check(ms, bound, f"discs_coverage, 5000 discs of {r_px} px at 512^2")


# ---------------------------------------------------------------------------------------------
# lines
# ---------------------------------------------------------------------------------------------


def _exact_thin_line(grid: Grid, a_m, b_m, mass_per_len: float) -> np.ndarray:
    """Liang-Barsky chord length of a straight line in every pixel, x line mass / pixel area."""
    (ax, bx), (ay, by) = grid.world_to_pixel(np.array([a_m[0], b_m[0]]), np.array([a_m[1], b_m[1]]))
    out = np.zeros(grid.shape)
    dx, dy = bx - ax, by - ay
    length_m = math.hypot(dx, dy) * grid.pixel_m
    for i in range(grid.ny):
        for j in range(grid.nx):
            t0, t1, ok = 0.0, 1.0, True
            for p, q in ((-dx, ax - j), (dx, j + 1 - ax), (-dy, ay - i), (dy, i + 1 - ay)):
                if p == 0.0:
                    ok = ok and q >= 0.0
                elif p < 0.0:
                    t0 = max(t0, q / p)
                else:
                    t1 = min(t1, q / p)
            if ok and t1 > t0:
                out[i, j] = (t1 - t0) * length_m * mass_per_len / grid.pixel_m**2
    return out


@pytest.mark.parametrize("name", list(GRIDS))
def test_thin_line_matches_exact_chord_lengths(name: str) -> None:
    grid = GRIDS[name]
    rng = np.random.default_rng(8)
    prof = R.wrinkle_profile(10e-9, width_m=0.5e-9)  # far below p / 4: one node
    for _ in range(6):
        a = np.array(grid.pixel_to_world(*rng.uniform(5, 40, 2)), dtype=float)
        ang = rng.uniform(0, 2 * math.pi)
        b = a + rng.uniform(8, 30) * grid.pixel_m * np.array([math.cos(ang), math.sin(ang)])
        pix, m = R.line_mass(grid, np.array([a, b]), prof)
        got = _dense(grid, pix, m)
        ref = _exact_thin_line(grid, a, b, prof.line_mass)
        assert np.abs(got - ref).max() <= 1e-5 * ref.max()
        assert np.abs(got.sum() - ref.sum()) <= 1e-6 * ref.sum()


def _shells(d: float, n: int, t: float = 0.335e-9) -> float:
    return 2 * math.pi * sum(d / 2 - (k + 0.5) * t for k in range(n))


@pytest.mark.parametrize(
    ("prof", "mu"),
    [
        (R.scroll_profile(50e-9, 3), _shells(50e-9, 3)),
        (R.scroll_profile(20e-9, 1), _shells(20e-9, 1)),
        (R.scroll_profile(100e-9, 10), _shells(100e-9, 10)),
        (R.wrinkle_profile(20e-9), 2 * 20e-9),
        (R.curl_profile(100e-9), math.pi * 100e-9 / 2),
        (R.curl_profile(200e-9, side=-1), math.pi * 200e-9 / 2),
        (R.ramp_profile(60e-9, 2.0, ramp_m=20e-9), 120e-9),
    ],
)
@pytest.mark.parametrize("pixel_m", [2e-9, 40e-9])
def test_long_line_carries_its_line_mass(prof: R.Profile, mu: float, pixel_m: float) -> None:
    assert prof.line_mass == pytest.approx(mu, rel=1e-6)
    grid = Grid(400, 300, pixel_m, rotation_rad=0.3, mirror=True)
    span = 120 * pixel_m
    verts = np.array([[-span, -0.3 * span], [0.1 * span, 0.2 * span], [span, 0.4 * span]])
    length = float(np.sum(np.hypot(*np.diff(verts, axis=0).T)))
    _, m = R.line_mass(grid, verts, prof)
    total = m.astype(np.float64).sum() * pixel_m**2
    assert total == pytest.approx(mu * length, rel=1e-4)
    assert abs(total / (mu * length) - 1.0) <= 1e-6


def test_line_mass_is_conserved_and_clipped_to_the_view() -> None:
    grid = GRIDS["rotated-mirrored"]
    prof = R.scroll_profile(30e-9, 4)
    c = np.array(grid.pixel_to_world(32.0, 24.0), dtype=float)
    d = np.array([math.cos(0.7), math.sin(0.7)])
    half = 2e-6  # far longer than the 0.6 um view
    pix, m = R.line_mass(grid, np.array([c - half * d, c + half * d]), prof)
    assert pix.min() >= 0 and pix.max() < grid.nx * grid.ny
    # the in-view length of the centre line, from the exact chord reference
    ref = _exact_thin_line(grid, c - half * d, c + half * d, 1.0)
    in_view_len = ref.sum() * grid.pixel_m**2
    total = m.astype(np.float64).sum() * grid.pixel_m**2
    # every node copy is clipped separately, so allow for the profile's width at the ends
    assert total == pytest.approx(prof.line_mass * in_view_len, rel=0.02)


def test_curl_lies_on_the_requested_side() -> None:
    grid = Grid(100, 100, 2e-9, rotation_rad=0.9, mirror=True)
    verts = np.array([[-50e-9, 0.0], [50e-9, 0.0]])  # along +x: the left side is +y
    for side in (1, -1):
        pix, m = R.line_mass(grid, verts, R.curl_profile(60e-9, side=side))
        _, y = grid.pixel_to_world(pix % grid.nx + 0.5, pix // grid.nx + 0.5)
        centroid_y = float(np.sum(m * y) / np.sum(m))
        assert np.sign(centroid_y) == side
        assert abs(centroid_y) == pytest.approx(30e-9 * 2 / math.pi * 0.9, rel=0.35)


@pytest.mark.parametrize("pixel_m", [2e-9, 7e-9, 40e-9])
def test_wide_profile_cross_section_is_area_averaged_to_one_quadrature_bin(pixel_m: float) -> None:
    # A line along x: each pixel row should receive the profile's integral over the row.
    # Across the line the profile is a quadrature of bins no wider than p / 4, each bin's
    # mass placed at its centre, so the cumulative cross-section may be off by at most the
    # heaviest bin at any row boundary -- and by nothing at all in total.
    p = pixel_m
    grid = Grid(50, 400, p)
    for prof in (R.scroll_profile(100e-9, 5), R.curl_profile(60e-9), R.wrinkle_profile(9e-9)):
        nodes = max(1, math.ceil((prof.hi_m - prof.lo_m) / (0.25 * p) - 1e-9))
        assert (prof.hi_m - prof.lo_m) / nodes <= 0.25 * p * (1 + 1e-9)
        heaviest = prof.bins(nodes)[1].max()
        for y0 in np.linspace(0.0, p, 5):
            pix, m = R.line_mass(grid, np.array([[-25 * p, y0], [25 * p, y0]]), prof)
            rows = _dense(grid, pix, m)[:, 10:40].mean(axis=1) * p  # amount . m per row
            y_edges = grid.pixel_to_world(np.zeros(401), np.arange(401.0))[1]
            exact = prof.cumulative(y_edges - y0)
            got = np.concatenate([[0.0], np.cumsum(rows)])
            assert np.abs(got - exact).max() <= heaviest * (1 + 1e-6)
            assert got[-1] == pytest.approx(prof.line_mass, rel=1e-6)


def test_profile_inputs_tabulated_and_callable() -> None:
    grid = GRIDS["axis"]
    verts = np.array([[-1e-7, -1e-7], [1e-7, 0.5e-7]])
    tab = R.line_mass(grid, verts, ([-5e-9, 0.0, 5e-9], [0.0, 2.0, 0.0]))
    ramp = R.line_mass(grid, verts, R.ramp_profile(5e-9, 2.0, ramp_m=5e-9))
    np.testing.assert_array_equal(tab[0], ramp[0])
    np.testing.assert_allclose(tab[1], ramp[1], rtol=1e-6, atol=1e-9)

    def gauss(s):
        return np.exp(-0.5 * (s / 3e-9) ** 2)

    _, m = R.line_mass(grid, verts, gauss, half_width_m=15e-9)
    length = float(np.hypot(*np.diff(verts, axis=0).T)[0])
    expect = math.sqrt(2 * math.pi) * 3e-9 * length
    assert m.astype(np.float64).sum() * grid.pixel_m**2 == pytest.approx(expect, rel=1e-4)
    with pytest.raises(ValueError):
        R.line_mass(grid, verts, gauss)


def test_profile_helpers_integrate_their_density() -> None:
    for prof in (
        R.scroll_profile(40e-9, 6),
        R.curl_profile(80e-9),
        R.curl_profile(80e-9, side=-1),
        R.wrinkle_profile(5e-9),
        R.ramp_profile(30e-9, 1.5, ramp_m=10e-9),
    ):
        s = np.linspace(prof.lo_m - 1e-9, prof.hi_m + 1e-9, 400001)
        dens = prof(s)
        assert np.all(dens >= 0.0)
        numeric = float(np.sum(0.5 * (dens[1:] + dens[:-1]) * np.diff(s)))
        assert numeric == pytest.approx(prof.line_mass, rel=2e-3)
        c = prof.cumulative(s)
        assert np.all(np.diff(c) >= -1e-18)
        assert c[0] == pytest.approx(0.0, abs=1e-15) and c[-1] == pytest.approx(prof.line_mass)
    with pytest.raises(ValueError):
        R.scroll_profile(2e-9, 5)
    with pytest.raises(ValueError):
        R.ramp_profile(1e-9, 1.0, ramp_m=2e-9)


# ---------------------------------------------------------------------------------------------
# points and accumulation
# ---------------------------------------------------------------------------------------------


def test_splat_points_conserves_amount_and_centroid() -> None:
    grid = GRIDS["rotated-mirrored"]
    rng = np.random.default_rng(9)
    n = 2000
    col, row = rng.uniform(0, grid.nx, n), rng.uniform(0, grid.ny, n)
    x, y = grid.pixel_to_world(col, row)
    amount = rng.uniform(1e-18, 5e-18, n)
    dense = R.splat_points(grid, x, y, amount)
    assert dense.dtype == np.float32 and dense.shape == grid.shape
    assert dense.astype(np.float64).sum() * grid.pixel_m**2 == pytest.approx(amount.sum(), 1e-6)
    # interior points keep their centroid (bilinear splat preserves the first moment)
    inner = (col > 1) & (col < grid.nx - 1) & (row > 1) & (row < grid.ny - 1)
    one = R.splat_points(grid, x[inner][:1], y[inner][:1], [1e-18]).astype(np.float64)
    jj, ii = np.meshgrid(np.arange(grid.nx) + 0.5, np.arange(grid.ny) + 0.5)
    assert np.sum(one * jj) / one.sum() == pytest.approx(col[inner][0], abs=1e-4)
    assert np.sum(one * ii) / one.sum() == pytest.approx(row[inner][0], abs=1e-4)
    # outside the view: nothing
    far = R.splat_points(grid, [1.0], [1.0], [1e-18])
    assert far.sum() == 0.0


def test_accumulate_adds_repeated_pixels_on_both_paths() -> None:
    rng = np.random.default_rng(10)
    for n in (10, 5000):
        dense = np.zeros((32, 32), dtype=np.float32)
        pix = rng.integers(0, 1024, n)
        vals = rng.uniform(0, 1, n)
        R.accumulate(dense, pix, vals)
        ref = np.zeros(1024)
        np.add.at(ref, pix, vals)
        np.testing.assert_allclose(dense.ravel(), ref, rtol=1e-5)
    with pytest.raises(ValueError):
        R.accumulate(np.zeros((8, 8))[:, ::2], np.array([0]), np.array([1.0]))


def test_gauss_profile_holds_its_line_mass() -> None:
    """A Gaussian cross-section: its bins hold its line mass exactly, half of its
    peak at half its FWHM."""
    p = R.gauss_profile(12e-9, 3.0)
    assert p.line_mass == pytest.approx(3.0, rel=1e-9)
    assert float(p.bins(7)[1].sum()) == pytest.approx(3.0, rel=1e-9)
    peak = float(p(np.array([0.0]))[0])
    assert float(p(np.array([6e-9]))[0]) == pytest.approx(0.5 * peak, rel=1e-6)
    with pytest.raises(ValueError):
        R.gauss_profile(0.0, 1.0)
