"""Crumpled suspended film and its openings (worlds/_crumple.py).

These tests hold the features to: a hole's network is a pure function of its hole; the network
holds the ridge length, junctions, free ends and crossings its parameters ask for; overlapping and
rotated views agree; the ridges are made of the hole's slack, so the hole's film is the same with
them as without them; the labels carry ridges and openings with their own contrast; the spec
refuses nonsense.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene.types import Grid
from autoacem_scene.worlds import _crumple
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid, FilmsOnGridSpec

UM, NM = 1e-6, 1e-9

# ---------------------------------------------------------------------------------------------
# a films world with networks over its holes
# ---------------------------------------------------------------------------------------------

QUIET = {k: 0.0 for k in (
    "bilayer_per_100um2", "few_layer_per_100um2", "multilayer_per_100um2", "tear_per_100um2",
    "fold_per_100um2", "wrinkle_per_100um2", "crumple_per_100um2", "pmma_cluster_per_100um2",
    "bubble_per_100um2", "particle_per_100um2", "contamination_per_square",
    "square_film_missing_fraction", "square_broken_fraction", "square_torn_fraction",
    "support_mottle_cv", "association_scale", "grid_window_broken_fraction",
    "grid_window_cracked_fraction", "adsorbate_nm_per_sheet")}  # fmt: skip
FILL = {"crumple_fill_share": 0.85, "crumple_fill_layers": [1.1, 9.0],
        "crumple_fill_size_um": [0.05, 0.4], "crumple_fill_centre_gain": 0.3}  # fmt: skip
NET = {
    "crumple_net_density_um_per_um2": 12.0, "crumple_net_line_mass_mean": 280.0,
    "crumple_net_light_fraction": 0.3, "crumple_net_light_mass_nm": [5.0, 20.0],
    "crumple_net_knots_per_um": 6.5, "crumple_net_end_fraction": 0.25,
    "crumple_net_degree4_fraction": 0.1, "crumple_net_turn_deg": 6.0,
    "crumple_net_end_taper_nm": 60.0, "crumple_net_centre_ratio": 3.0,
    "crumple_net_centre_radius": 0.4,
}  # fmt: skip


def _film(mm: Any, key: str = "MoS2") -> float:
    """The view's film of ``key`` (sheets x nm^2: in nm, so that ``pytest.approx``'s absolute
    floor of 1e-12 never decides)."""
    a = mm.amounts.get(key)
    return 0.0 if a is None else float(a.sum(dtype=np.float64)) * (mm.grid.pixel_m / NM) ** 2


def _nets(spec: dict, n: int = 8, seed: int = 0) -> tuple[_crumple.Nets, _crumple.NetKnobs, float]:
    s = FilmsOnGridSpec.from_dict(dict(FILL, **spec))
    kn = _crumple.solve_knobs(s)
    cx = np.arange(n) * 5e-6
    hh = (np.arange(n, dtype=np.uint64) + np.uint64(1000 * seed + 1)) * np.uint64(0x9E3779B1)
    return _crumple.hole_nets(s, kn, 77, cx, np.zeros(n), np.full(n, 1e-6), hh), kn, 1e-6


@pytest.mark.parametrize(
    "case",
    [
        {},
        {"crumple_net_density_um_per_um2": 6.0, "crumple_net_knots_per_um": 3.0,
         "crumple_net_end_fraction": 0.5},
        {"crumple_net_density_um_per_um2": 18.0, "crumple_net_knots_per_um": 9.0,
         "crumple_net_end_fraction": 0.2, "crumple_net_degree4_fraction": 0.05},
    ],
)  # fmt: skip
def test_the_network_holds_what_its_parameters_ask(case: dict) -> None:
    """Ridge length per area exactly (the cut-off); junctions per area within 15 % of
    knots_per_um x density; the free-end and degree-4 shares within 0.06 (rim crossings and
    tips ending at the rim are neither)."""
    spec = dict(NET, **case)
    nets, kn, r = _nets(spec, 8)
    area = 8 * math.pi * r * r
    rho = spec["crumple_net_density_um_per_um2"]
    assert nets.hole_length.sum() / area / 1e6 == pytest.approx(rho, rel=0.01)
    assert kn.feasible
    knots = (nets.n_t + nets.n_x).sum() / area / 1e12
    assert knots == pytest.approx(spec["crumple_net_knots_per_um"] * rho, rel=0.15)
    t, x, f = nets.n_t.sum(), nets.n_x.sum(), nets.n_free.sum()
    assert f / (f + 3 * t + 4 * x) == pytest.approx(spec["crumple_net_end_fraction"], abs=0.06)
    assert x / (t + x) == pytest.approx(spec["crumple_net_degree4_fraction"], abs=0.06)
    # the line masses: a heavy exponential and a light share, length-weighted
    heavy = nets.mass > spec["crumple_net_light_mass_nm"][1] * NM * 1.0001
    light_share = float(nets.length[~heavy].sum() / nets.length.sum())
    assert light_share == pytest.approx(spec["crumple_net_light_fraction"], abs=0.08)
    m = nets.mass[heavy] / NM - 10.0  # over the least heavy line mass (the spec's default)
    assert float(np.average(m, weights=nets.length[heavy])) == pytest.approx(
        spec["crumple_net_line_mass_mean"], rel=0.15
    )


def test_ridges_are_denser_at_a_holes_centre_and_radial_in_the_band() -> None:
    nets, _, r = _nets(dict(NET, crumple_rim_band_nm=250.0, crumple_rim_radial_order=0.9), 8)
    a0, a1, sl, rid = _crumple.steps(nets.v0, nets.vn, nets.vx, nets.vy)
    hx = nets.hole[rid] * 5e-6
    mx = 0.5 * (nets.vx[a0] + nets.vx[a1]) - hx
    my = 0.5 * (nets.vy[a0] + nets.vy[a1])
    rr = np.hypot(mx, my) / r
    inner = sl[rr < 0.5].sum() / (math.pi * 0.25)
    outer = sl[(rr > 0.75) & (rr < 0.95)].sum() / (math.pi * (0.95**2 - 0.75**2))
    assert inner > 1.5 * outer
    ang = np.arctan2(nets.vy[a1] - nets.vy[a0], nets.vx[a1] - nets.vx[a0])
    cos2 = np.cos(2.0 * (ang - np.arctan2(my, mx)))
    band = (rr > 0.8) & (rr < 1.0) & (nets.kind[rid] < 2)
    assert float(np.average(cos2[band], weights=sl[band])) > 0.3
    assert float(np.average(cos2[rr < 0.5], weights=sl[rr < 0.5])) == pytest.approx(0.0, abs=0.1)


# ---------------------------------------------------------------------------------------------
# fold edges, birth-ranked masses, clusters, the band's ridges, sketches
# ---------------------------------------------------------------------------------------------


def _rank(nets: _crumple.Nets) -> np.ndarray:
    """Each network ridge's birth rank in its hole (creases, then branches: the order of the
    flat arrays within a hole), 0..1; nan for rim crossings."""
    out = np.full(nets.hole.size, np.nan)
    for h in np.unique(nets.hole):
        k = np.flatnonzero((nets.hole == h) & (nets.kind < 2))
        out[k] = (np.arange(k.size) + 0.5) / k.size
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def test_heavy_creases_are_born_first() -> None:
    """``crumple_net_mass_rank_corr``: a ridge's line mass falls with its birth rank (Spearman
    near -r for the normal copula); 0 leaves them independent."""
    for r_, lo, hi in ((0.8, -1.0, -0.5), (0.0, -0.12, 0.12)):
        nets, _, _ = _nets(dict(NET, crumple_net_mass_rank_corr=r_), 6)
        rank = _rank(nets)
        k = np.isfinite(rank)
        assert lo < _spearman(rank[k], nets.mass[k]) < hi


def test_the_line_mass_varies_along_a_ridge_and_keeps_its_total() -> None:
    """``crumple_net_mass_along_cv``: the vertex factors of a long untapered ridge scatter by
    about the cv, and every ridge's factors hold its tapered length (the trapezoid over its
    steps, with and without the variation)."""
    spec = dict(NET, crumple_net_mass_along_cv=0.5, crumple_net_mass_along_corr_nm=60.0,
                crumple_net_end_taper_nm=0.0)  # fmt: skip
    nets, _, _ = _nets(spec, 6)
    flat, _, _ = _nets(dict(spec, crumple_net_mass_along_cv=0.0), 6)
    a0, a1, sl, rid = _crumple.steps(nets.v0, nets.vn, nets.vx, nets.vy)
    held = np.bincount(rid, 0.5 * sl * (nets.vfac[a0] + nets.vfac[a1]), minlength=nets.vn.size)
    held0 = np.bincount(rid, 0.5 * sl * (flat.vfac[a0] + flat.vfac[a1]), minlength=flat.vn.size)
    np.testing.assert_allclose(held, held0, rtol=1e-9)
    cvs = []
    for i in np.flatnonzero(nets.length > 300 * NM):
        f = nets.vfac[nets.v0[i] : nets.v0[i] + nets.vn[i]]
        cvs.append(f.std() / f.mean())
    assert len(cvs) > 10
    assert float(np.median(cvs)) == pytest.approx(0.5, abs=0.2)
    assert np.all(flat.vfac <= 1.0 + 1e-12)


def test_ridges_turn_and_kink_as_asked() -> None:
    """``crumple_net_turn_deg`` and ``crumple_net_kink_*``: without either a ridge is
    straight; a smooth turn bends it; kinks add sharp bends at their rate."""

    def bends(spec: dict) -> tuple[np.ndarray, np.ndarray]:
        nets, _, _ = _nets(spec, 4)
        a0, a1, sl, rid = _crumple.steps(nets.v0, nets.vn, nets.vx, nets.vy)
        ang = np.arctan2(nets.vy[a1] - nets.vy[a0], nets.vx[a1] - nets.vx[a0])
        same = (rid[1:] == rid[:-1]) & (sl[1:] > 0.99 * _crumple.STEP_M)
        same &= sl[:-1] > 0.99 * _crumple.STEP_M
        d = np.angle(np.exp(1j * (ang[1:] - ang[:-1])))[same]
        chord = np.hypot(nets.vx[nets.v0 + nets.vn - 1] - nets.vx[nets.v0],
                         nets.vy[nets.v0 + nets.vn - 1] - nets.vy[nets.v0])  # fmt: skip
        return np.degrees(d), nets.length / np.maximum(chord, 1e-30)

    d, tort = bends(dict(NET, crumple_net_turn_deg=0.0))
    assert float(np.abs(d).max()) < 1e-6 and float(tort.max()) < 1.0 + 1e-9
    d, tort = bends(dict(NET, crumple_net_turn_deg=8.0))
    assert float(np.std(d)) == pytest.approx(8.0 * math.sqrt(2.0), rel=0.1)  # per 20 nm step
    assert float(np.mean(tort[np.isfinite(tort)])) > 1.005
    d, _ = bends(dict(NET, crumple_net_turn_deg=2.0, crumple_net_kink_per_um=10.0,
                      crumple_net_kink_deg=40.0))  # fmt: skip
    share = float(np.mean(np.abs(d) > 15.0))  # a kink of sd 40 deg beats 15 deg 71 % of the time
    assert share == pytest.approx(10.0 * 0.02 * 0.71, rel=0.25)


def test_a_holes_ridges_cluster_off_its_centre() -> None:
    """``crumple_net_cluster_offset``: the density peak sits that share of the radius from the
    hole's centre (a hashed direction per hole), so the ridge length's centroid moves off it."""

    def offsets(off: float) -> np.ndarray:
        nets, _, r = _nets(dict(NET, crumple_net_cluster_offset=off, crumple_net_centre_ratio=8.0,
                                crumple_net_centre_radius=0.25), 8)  # fmt: skip
        a0, a1, sl, rid = _crumple.steps(nets.v0, nets.vn, nets.vx, nets.vy)
        h = nets.hole[rid]
        net = nets.kind[rid] < 2
        mx = 0.5 * (nets.vx[a0] + nets.vx[a1]) - h * 5e-6
        my = 0.5 * (nets.vy[a0] + nets.vy[a1])
        w_ = sl * net
        cx = np.bincount(h, w_ * mx, minlength=8) / np.bincount(h, w_, minlength=8)
        cy = np.bincount(h, w_ * my, minlength=8) / np.bincount(h, w_, minlength=8)
        return np.hypot(cx, cy) / r

    assert float(np.median(offsets(0.0))) < 0.06
    assert float(np.median(offsets(0.5))) > 0.1


def test_the_band_holds_fewer_ridge_seeds() -> None:
    """``crumple_rim_band_net_level``: crease seeds in the rim band are kept at that share, so
    the band's ridge length falls against the interior's (the hole's total kept exact)."""

    def band_share(level: float) -> float:
        nets, _, r = _nets(dict(NET, crumple_rim_band_nm=250.0, crumple_rim_band_net_level=level,
                                crumple_net_centre_ratio=1.0), 8)  # fmt: skip
        a0, a1, sl, rid = _crumple.steps(nets.v0, nets.vn, nets.vx, nets.vy)
        mx = 0.5 * (nets.vx[a0] + nets.vx[a1]) - nets.hole[rid] * 5e-6
        my = 0.5 * (nets.vy[a0] + nets.vy[a1])
        rr = np.hypot(mx, my) / r
        net = nets.kind[rid] < 2
        assert nets.hole_length.sum() / (8 * math.pi * r * r) / 1e6 == pytest.approx(12.0, rel=0.01)
        return float(sl[net & (rr > 0.75) & (rr < 1.0)].sum() / sl[net].sum())

    full, thin = band_share(1.0), band_share(0.3)
    assert thin < 0.8 * full


def test_the_light_ridges_and_the_widths_follow_their_laws() -> None:
    """Light ridges' line masses are log-uniform in ``crumple_net_light_mass_nm``; a heavy
    ridge's FWHM grows as its line mass to ``crumple_net_fwhm_mass_exponent``."""
    spec = dict(NET, crumple_net_light_fraction=0.4, crumple_net_light_mass_nm=[4.0, 36.0],
                crumple_net_fwhm_scatter=0.2, crumple_net_line_mass_min=40.0)  # fmt: skip
    nets, _, _ = _nets(spec, 8)
    m = nets.mass[nets.kind < 2] / NM
    light = m < 36.0 * 1.0001
    q = np.log(m[light] / 4.0) / math.log(9.0)
    assert float(q.min()) >= -1e-9 and float(q.max()) <= 1.0 + 1e-9
    assert np.quantile(q, [0.25, 0.5, 0.75]) == pytest.approx([0.25, 0.5, 0.75], abs=0.07)
    for expo in (0.3, 0.8):
        nets, _, _ = _nets(dict(spec, crumple_net_fwhm_mass_exponent=expo), 8)
        heavy = (nets.kind < 2) & (nets.mass / NM > 40.0)
        x, y = np.log(nets.mass[heavy]), np.log(nets.fwhm[heavy])
        assert float(np.polyfit(x, y, 1)[0]) == pytest.approx(expo, abs=0.08)


def test_bunch_outlines_keep_their_area() -> None:
    """``crumple_fill_angle_jitter`` and ``crumple_fill_elongation`` reshape the bunches but
    keep each one's area (so their share of the film); the elongation stretches them."""
    s0 = FilmsOnGridSpec.from_dict(FILL)
    s1 = FilmsOnGridSpec.from_dict(dict(FILL, crumple_fill_angle_jitter=0.6,
                                        crumple_fill_elongation=[2.0, 3.0]))  # fmt: skip
    n = 400
    h = np.arange(n, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(5)
    u = np.random.default_rng(1).random((n, 9))
    d = np.full(n, 2e-7)
    x, y = np.zeros(n), np.zeros(n)
    v0, a0, l0, _ = _crumple.bunch_shapes(s0, 0.3, u, h, d, x, y)
    v1, a1, l1, _ = _crumple.bunch_shapes(s1, 0.3, u, h, d, x, y)
    np.testing.assert_allclose(np.abs(a1), np.abs(a0), rtol=1e-9)
    np.testing.assert_array_equal(l0, l1)

    def aspect(v: np.ndarray) -> np.ndarray:
        c = v - v.mean(axis=1, keepdims=True)
        ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", c, c))
        return np.sqrt(ev[:, 1] / ev[:, 0])

    assert float(np.median(aspect(v0))) < 1.4
    assert float(np.median(aspect(v1))) > 2.0


def test_rim_crossings_start_inside_the_rim() -> None:
    """``crumple_rim_cross_depth_nm``: a rim crossing starts that far inside the rim and runs
    out radially."""
    nets, _, r = _nets(dict(NET, crumple_rim_cross_per_um=2.0,
                            crumple_rim_cross_depth_nm=[100.0, 160.0]), 8)  # fmt: skip
    k = np.flatnonzero(nets.kind == 2)
    assert k.size > 20
    x0 = nets.vx[nets.v0[k]] - nets.hole[k] * 5e-6
    y0 = nets.vy[nets.v0[k]]
    depth = (r - np.hypot(x0, y0)) / NM
    assert float(depth.min()) >= 100.0 - 1e-6 and float(depth.max()) <= 160.0 + 1e-6
    assert float(depth.max() - depth.min()) > 40.0


def test_a_network_asking_for_too_short_ridges_is_held_to_two_steps() -> None:
    """Many knots and many free ends at once ask for tips shorter than two steps: the spec is
    accepted, its knobs hold the tips at two steps and say they missed the target (the cost
    bounded: no swarm of ridges a few nm long)."""
    spec = dict(NET, crumple_net_knots_per_um=30.0, crumple_net_end_fraction=0.6)
    s = FilmsOnGridSpec.from_dict(dict(FILL, **spec))
    kn = _crumple.solve_knobs(s)
    assert kn.tip_m == pytest.approx(2.0 * _crumple.STEP_M) and not kn.feasible
    nets, _, _ = _nets(spec, 2)
    assert nets.hole.size < 4000


# ---------------------------------------------------------------------------------------------
# support-film products, and openings past their cap
# ---------------------------------------------------------------------------------------------


#: A lattice support-film product (a test geometry, no vendor's): 2 um holes 2 um apart.
LATTICE = {"name": "test lattice", "base": "lattice", "lattice": "square",
           "hole_diameter_um": 2.0, "hole_spacing_um": 2.0}  # fmt: skip


@pytest.mark.parametrize("per_square", [False, True])
def test_hole_features_lie_over_a_support_films_holes(per_square: bool) -> None:
    """With a lattice support-film product the holes are the product's: torn holes, openings
    and networks lie over them, not over the generic lattice the spec still carries."""
    product = dict(LATTICE, **({"square_angle_deg": 10.0, "square_offset": 0.3} if per_square
                                else {}))  # fmt: skip
    spec = dict(QUIET, **FILL, **NET, film_phase="MoS2", support="holey", holes="regular",
                hole_pitch_um=3.0, hole_diameter_um=1.2, support_film=product,
                hole_film_intact_fraction=0.5, hole_film_partial_fraction=0.0,
                hole_tear_treated_fraction=0.0, crumple_open_fraction=0.05)  # fmt: skip
    w = FilmsOnGrid(3, spec)
    b = w.placement_boxes()[len(w.placement_boxes()) // 2]
    g = Grid(512, 512, 30e-9, 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]), 0.2)
    mm = w.render(g)
    in_hole = np.zeros(g.nx * g.ny, dtype=bool)
    holes = [q for q in mm.instances if q.cls == "hole"]
    for q in holes:
        in_hole[q.pixels[q.weights > 0.5]] = True
    assert len(holes) > 10
    torn = [q for q in mm.instances if q.cls == "tear" and q.attrs.get("over_hole") == 1]
    assert sum(q.attrs.get("kind") == "opening" for q in torn) > 5
    assert sum(q.attrs.get("kind") != "opening" for q in torn) > 3
    for q in torn:  # each centred in a hole; a torn hole's film gone over the hole's disc
        col = int(np.average(q.pixels % g.nx, weights=q.weights))
        row = int(np.average(q.pixels // g.nx, weights=q.weights))
        assert in_hole[row * g.nx + col], q.attrs.get("kind")
        full = q.pixels[q.weights > 0.5]
        if q.attrs.get("kind") != "opening" and full.size:
            assert float(in_hole[full].mean()) > 0.9
    # a whole hole's network, labelled at 5 nm a pixel, lies in it
    tears = [t for t in torn if t.attrs.get("kind") != "opening"]
    whole = next(q for q in holes if not any(np.isin(t.pixels, q.pixels).any() for t in tears)
                 and q.pixels.size > 2000)  # fmt: skip
    x, y = g.pixel_to_world(whole.pixels % g.nx + 0.5, whole.pixels // g.nx + 0.5)
    g2 = Grid(512, 512, 5e-9, float(np.mean(x)), float(np.mean(y)))
    mm2 = w.render(g2)
    in_hole2 = np.zeros(g2.nx * g2.ny, dtype=bool)
    for q in mm2.instances:
        if q.cls == "hole":
            in_hole2[q.pixels[q.weights > 0.5]] = True
    ridges = [q for q in mm2.instances if q.attrs.get("net") == 1 and q.attrs["kind"] != "rim_cross"]
    assert len(ridges) > 20
    px = np.concatenate([q.pixels for q in ridges])
    assert float(in_hole2[px].mean()) > 0.97
    assert _crumple.hole_radius(w.spec, w) == pytest.approx(1.0 * UM)  # the product's


#: A lattice support-film product of large holes (a test geometry, no vendor's): 8 um holes
#: 3 um apart, with hundreds of openings in each at the films_nh050d2 entry's share.
BIG_HOLES = {"name": "test big holes", "base": "lattice", "lattice": "square",
             "hole_diameter_um": 8.0, "hole_spacing_um": 3.0}  # fmt: skip


def _big_holes(**over: Any) -> FilmsOnGrid:
    """A film over ``BIG_HOLES``, its holes torn and opened."""
    spec = dict(QUIET, film_phase="MoS2", support="holey", holes="regular", hole_pitch_um=3.0,
                hole_diameter_um=1.2, support_film=BIG_HOLES, hole_film_intact_fraction=0.6,
                hole_film_partial_fraction=0.5, crumple_open_fraction=0.05)  # fmt: skip
    return FilmsOnGrid(3, dict(spec, **over))


def _big_holes_grid(w: FilmsOnGrid, fov: float) -> Grid:
    b = w.placement_boxes()[len(w.placement_boxes()) // 2]
    return Grid(512, 512, fov / 512, 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]), 0.2)


def test_openings_past_their_cap_take_their_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """Openings that would number more than ``_MAX_OPENINGS`` in expectation (large holes at
    a wide field) are not drawn one by one: the whole holes lose their share of film over
    their discs, about the film the drawn openings take (a support
    film's 8 um holes at a 300 um field would draw ~140 000 openings, 90 ms)."""
    w, bare = _big_holes(), _big_holes(crumple_open_fraction=0.0)
    g = _big_holes_grid(w, 300e-6)
    calls: list[bool] = []
    share = _crumple._open_share

    def spy(m: Any, holes: Any = None) -> None:
        calls.append(holes is not None)
        share(m, holes)

    monkeypatch.setattr(_crumple, "_open_share", spy)
    film0 = _film(bare.render(g))
    capped = w.render(g)
    assert calls == [True]  # past the openings' cap, their holes listed
    assert not any(q.attrs.get("kind") == "opening" for q in capped.instances)
    monkeypatch.setattr(_crumple, "_MAX_OPENINGS", 10**9)
    drawn = w.render(g)
    assert calls == [True]
    assert sum(q.attrs.get("kind") == "opening" for q in drawn.instances) > 100
    assert film0 - _film(capped) == pytest.approx(film0 - _film(drawn), rel=0.05)


@pytest.mark.slow
def test_render_cost_over_a_support_films_large_holes() -> None:
    """A 512^2 view of the film over a lattice product's 8 um holes, torn and opened, with
    and without its openings (world render only, one core, best of five, in turn): the
    openings may add at most 30 ms at any field from 10 to 300 um, the world at most 75 ms
    (about twice their costs at rest, ``_timing``; drawn one by one past
    a field of ~100 um, ~100 000 of them added 60 ms at 300 um)."""
    worlds = {"open": _big_holes(), "none": _big_holes(crumple_open_fraction=0.0)}
    out: dict[str, dict[float, float]] = {k: {} for k in worlds}
    clock = Clock()
    for fov in (10e-6, 20e-6, 60e-6, 100e-6, 150e-6, 300e-6):
        g = _big_holes_grid(worlds["open"], fov)
        ts: dict[str, list[float]] = {k: [] for k in worlds}
        for w in worlds.values():
            w.render(g)
        for _ in range(5):
            for name, w in worlds.items():
                ts[name].append(clock.time(w.render, g))
        for name in worlds:
            out[name][round(fov / UM)] = 1e3 * float(np.min(ts[name]))
    show = {n: {k: round(v, 1) for k, v in out[n].items()} for n in out}
    print("render ms at 512^2 by field (um), with openings:", show["open"], "without:",
          show["none"])  # fmt: skip
    added = [out["open"][f] - out["none"][f] for f in out["open"]]
    clock.check(max(added), 30.0, "openings over large holes, most added at a field")
    clock.check(max(out["open"].values()), 75.0, "film over large holes, slowest field")


@pytest.mark.parametrize(
    "bad",
    [
        {"crumple_net_density_um_per_um2": -1.0},
        {"crumple_net_line_mass_mean": 0.0},
        {"crumple_net_end_fraction": 1.0},
        {"crumple_net_degree4_fraction": 0.95},
        {"crumple_net_light_fraction": 1.0},
        {"crumple_net_turn_deg": 90.0},
        {"crumple_net_centre_ratio": 0.5},
        {"crumple_net_centre_ratio": 30.0, "crumple_net_centre_radius": 0.6},
        {"crumple_net_branch_angle_deg": [0.0, 90.0]},
        {"crumple_rim_radial_order": 1.5},
        {"crumple_open_fraction": 0.7},
        {"crumple_open_convexity": 0.4},
    ],
)
def test_the_spec_refuses_nonsense(bad: dict) -> None:
    with pytest.raises((ValueError, TypeError)):
        FilmsOnGridSpec.from_dict(bad)
