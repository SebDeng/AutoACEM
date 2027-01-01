"""The FIB lift-out half-grid world: spec, contract, determinism, agreement between views,
geometry against the profile, physics at typical survey settings, and labels."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from _timing import Clock
from _world_contract import check_map
from autoacem_scene import imaging, labels, scattering
from autoacem_scene.render import render_view as _render_view
from autoacem_scene.types import (
    CameraResponse,
    Grid,
    Instance,
    MaterialMap,
    StemDetector,
    StemOptics,
    StemResponse,
    TemOptics,
)
from autoacem_scene.worlds.base import CompactMaterialMap, Footprint
from autoacem_scene.worlds.fib_half_grid import (
    FibHalfGrid,
    FibHalfGridSpec,
    _window_nm,
    spec_key_problem,
)

#: The classes this world emits.
CLASSES = {
    "carrier", "post", "label_mark", "lamella", "thin_window", "pt_cap", "weld",
    "redeposition", "contamination",
}  # fmt: skip
#: Typical survey rings at 300 kV.
DETECTORS = (
    StemDetector("HAADF", 61e-3, 200e-3),
    StemDetector("DF-S", 10.13e-3, 51.71e-3),
    StemDetector("BF-S", 0.0, 9.81e-3),
)
#: A measured-like profile without manufacturing scatter or roughness, for geometry.
PROFILE = {
    "disc_diameter_um": 2997.0,
    "chord_offset_um": 110.0,
    "bottom_cut_um": 1174.0,
    "wall_inner_x_um": 1075.0,
    "wall_height_um": 313.0,
    "wall_top_slope_deg": 14.0,
    "wall_fillet_um": 45.0,
    "posts": [[-456.0, 110.0, 174.0], [-101.0, 51.0, 181.0], [100.0, 56.0, 178.0],
              [454.0, 108.0, 167.0]],
    "post_draft_deg": 1.5,
    "post_root_fillet_um": 15.0,
    "post_tip_round_um": 5.0,
    "post_notch_depth_um": 15.0,
    "label_dots": [[[0, 0]], [[-0.5, 0], [0.5, 0]], [[0, 0], [0, 1], [0, 2]],
                   [[-0.5, 0], [0.5, 0], [-0.5, 1], [0.5, 1]]],
    "label_dot_diameter_um": 32.0,
    "label_dot_first_row_um": 90.0,
    "numeral": "4",
    "numeral_box_um": [-757.0, -421.0, 331.0, 820.0],
    "edge_roughness_nm": 0.0,
}  # fmt: skip
#: Every lamella feature on, deterministic shapes.
RICH = {
    "lamella_count": [4, 4],
    "lamellae_per_post_max": 1,
    "lamella_missing_fraction": 0.0,
    "window_broken_fraction": 0.0,
    "needle_stub_fraction": 1.0,
    "redeposition_fraction": 1.0,
    "lamella_contamination_mean": 3.0,
    "lamella_angle_spread_deg": 0.0,
    "debris_per_post": 1.0,
    "numeral": "4",
}


def _flank_view(w: FibHalfGrid, n: int = 256, fov: float = 22.4e-6, k: int = 0, **kw) -> Grid:
    """A view centred on lamella k, a little toward its post (a survey frame along a flank)."""
    lam = w.lamellae[k]
    cx = lam.anchor[0] + 0.3 * lam.reach * lam.u[0]
    cy = lam.anchor[1] + 0.3 * lam.reach * lam.u[1]
    return Grid(n, n, fov / n, cx, cy, **kw)


def _open_total(mm: MaterialMap, key: str, mask: np.ndarray | None = None) -> float:
    """A phase's amount integrated over its pixels' open share (amounts are per open part)."""
    a = mm.amounts.get(key, np.zeros(mm.grid.shape)).astype(np.float64)
    a = a * (1.0 - mm.opaque.astype(np.float64))
    return float(a[mask].sum() if mask is not None else a.sum())


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def test_spec_defaults_are_generic_and_round_trip() -> None:
    s = FibHalfGridSpec()
    assert s.carrier_phase == "Cu" and s.lamella_phase == "Si" and len(s.posts) == 4
    assert s.wall_inner_x_um == 0.0 and s.bottom_cut_um == 0.0 and s.numeral == ""
    d = s.to_dict()
    json.dumps(d)
    assert FibHalfGridSpec.from_dict(d) == s
    assert isinstance(d["posts"][0], list) and isinstance(d["window_width_um"], list)


def test_from_dict_takes_posts_as_objects_or_triples_and_numpy_numbers() -> None:
    a = FibHalfGridSpec.from_dict(
        {
            "posts": [
                {"x_um": -100, "width_um": 50, "height_um": 180},
                {"x_um": 100, "width_um": 50, "height_um": 180},
            ]
        }
    )
    b = FibHalfGridSpec.from_dict({"posts": [[-100, 50, 180], [np.float64(100), 50, 180]],
                                   "lamella_count": [np.int64(1), 2]})  # fmt: skip
    assert a.posts == b.posts == ((-100, 50, 180), (100, 50, 180))
    assert b.lamella_count == (1, 2) and all(type(v) is int for v in b.lamella_count)


def test_from_dict_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="lamella_cuont"):
        FibHalfGridSpec.from_dict({"lamella_cuont": [1, 2]})
    assert spec_key_problem("lamella_count") is None
    assert "unknown" in spec_key_problem("associations.x.rate")


@pytest.mark.parametrize(
    "bad",
    [
        {"carrier_phase": "Au"},
        {"lamella_phase": "graphene"},
        {"posts": [[100, 50, 180], [-100, 50, 180]]},  # not left to right
        {"posts": [[0, 50, 180], [40, 50, 180]]},  # overlapping
        {"posts": [[1500, 50, 180]]},  # beyond the flat edge
        {"post_draft_deg": -1.0},
        {"post_tip_round_um": 40.0},
        {"opaque_um": 30.0},
        {"window_count": [0, 3]},
        {"lamella_count": [3, 1]},
        {"window_wedge_nm_per_um": [3.0, -1.0]},  # signed, but lo <= hi
        {"leak_fraction": 1.5},
        {"cap_ibid_pt_fraction": [0.6, 0.7], "cap_ibid_ga_fraction": [0.2, 0.35]},
        {"numeral": "A"},
        {"numeral": "44", "numeral_stroke_um": 100.0},
        {"label_dot_diameter_um": 120.0},
        {"wall_inner_x_um": 600.0},
        {"edge_wall_um": 0.0},
        {"lamella_reach_um": [5.0, 1.0]},
        {"label_dot_kind": "groove"},
        {"lamella_count": [9, 9], "lamellae_per_post_max": 2},  # 4 posts hold at most 8
        {"post_notch_depth_um": 100.0, "posts": [[-200.0, 120.0, 180.0], [200.0, 60.0, 180.0]]},
        {"lamella_angle_spread_deg": 60.0},
        {"label_dots": [[[0, 0]], [[0, 0]], [[0, 0]], [[0, 0]]], "label_dot_first_row_um": 1600.0},
        {"posts": [[-100.0, 50.0, 180.0], [0.0, 50.0, 180.0]],
         "label_dots": [[[0, 0], [1, 0]], [[0, 0]]], "label_dot_pitch_um": 100.0},
        {"numeral": "4", "numeral_box_um": [-760.0, -420.0, 50.0, 820.0]},  # over post 0's dot
        {"numeral": "4", "numeral_box_um": [-760.0, -420.0, 330.0, 1500.0]},  # off the disc
    ],
)
def test_spec_rejects_bad_values(bad: dict) -> None:
    with pytest.raises(ValueError):
        FibHalfGridSpec.from_dict(bad)


@pytest.mark.parametrize(
    ("bad", "field"),
    [
        ({"window_nm": 50.0}, "window_nm"),  # a number for a range
        ({"lamella_reach_um": 10.0}, "lamella_reach_um"),
        ({"edge_wall_um": [0.1, 0.2]}, "edge_wall_um"),  # a range for a number
        ({"bend_strength": 0.4}, "bend_strength"),
    ],
)
def test_ranges_and_numbers_are_told_apart_by_their_field(bad: dict, field: str) -> None:
    """A number given for a range, or a pair for a number, fails when the spec is built,
    naming the field (it used to pass and then raise a TypeError mid-render)."""
    with pytest.raises(ValueError, match=field):
        FibHalfGridSpec.from_dict(bad)


def test_posts_may_come_as_a_numpy_array() -> None:
    posts = np.array([[-100.0, 50.0, 180.0], [100.0, 50.0, 180.0]])
    a = FibHalfGridSpec.from_dict({"posts": posts})
    assert a.posts == ((-100.0, 50.0, 180.0), (100.0, 50.0, 180.0))


# ---------------------------------------------------------------------------------------------
# the contract, determinism, views that agree
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "grid",
    [
        Grid(300, 160, 10e-6, 0.0, -0.45e-3),  # the whole half grid
        Grid(128, 128, 1.25e-6, -101e-6, 100e-6, 0.4),  # LM 40x pixels, a post
        Grid(96, 96, 2e-6, -600e-6, -560e-6, 1.1, mirror=True),  # the numeral
    ],
)
def test_render_meets_the_contract(grid: Grid) -> None:
    w = FibHalfGrid(5, dict(PROFILE, **RICH))
    mm = w.render(grid)
    check_map(mm, w.phases(), CLASSES)
    assert any(i.cls == "carrier" for i in mm.instances)


@pytest.mark.parametrize(("rot", "mirror"), [(0.0, False), (0.7, True), (2.9, False)])
def test_a_flank_view_meets_the_contract(rot: float, mirror: bool) -> None:
    w = FibHalfGrid(5, dict(PROFILE, **RICH))
    for k in range(len(w.lamellae)):
        mm = w.render(_flank_view(w, 160, k=k, rotation_rad=rot, mirror=mirror))
        check_map(mm, w.phases(), CLASSES)
        assert {"lamella", "pt_cap", "weld"} <= {i.cls for i in mm.instances}


def test_render_is_deterministic_and_seeded() -> None:
    a, b = FibHalfGrid(3, RICH), FibHalfGrid(3, RICH)
    g = _flank_view(a, 128)
    ma, mb = a.render(g), b.render(g)
    for k in ma.amounts:
        np.testing.assert_array_equal(ma.amounts[k], mb.amounts[k])
    np.testing.assert_array_equal(ma.opaque, mb.opaque)
    assert [(i.id, i.parent_id, i.cls) for i in ma.instances] == [
        (i.id, i.parent_id, i.cls) for i in mb.instances
    ]
    c = FibHalfGrid(4, RICH)
    assert [lam.anchor for lam in c.lamellae] != [lam.anchor for lam in a.lamellae]


@pytest.mark.parametrize("rot", [0.0, 0.45])
def test_overlapping_views_agree_after_area_averaging(rot: float) -> None:
    w = FibHalfGrid(7, dict(RICH, edge_roughness_nm=80.0, leak_fraction=0.01))
    lam = w.lamellae[0]
    coarse = Grid(120, 120, 0.2e-6, *lam.anchor, rot)
    # a fine grid whose pixels tile the coarse ones 5 x 5, off-centre in the coarse view
    cx, cy = coarse.pixel_to_world(56.0, 64.0)
    fine = Grid(300, 300, 0.04e-6, float(cx), float(cy), rot)
    mc, mf = w.render(coarse), w.render(fine)
    # the fine view covers coarse columns 26..86 and rows 34..94
    sl = (slice(34, 94), slice(26, 86))

    def block(a: np.ndarray) -> np.ndarray:
        return a.reshape(60, 5, 60, 5).mean(axis=(1, 3))

    diff = np.abs(mc.opaque[sl].astype(np.float64) - block(mf.opaque.astype(np.float64)))
    # equal but at edge pixels, where a coarse pixel's box filter takes the edge as
    # straight over the pixel and the fine ones follow its roughness (aligned views of one
    # pixel size agree exactly: test_aligned_views_agree_exactly)
    assert diff.max() < 0.08 and diff.mean() < 1e-3
    for key in sorted(set(mc.amounts) | set(mf.amounts)):
        a = (mc.amounts.get(key, np.zeros(coarse.shape)) * (1 - mc.opaque))[sl].sum()
        b = block(mf.amounts.get(key, np.zeros(fine.shape)) * (1 - mf.opaque)).sum()
        assert b == pytest.approx(a, rel=0.03, abs=float(1e-3 * max(a, b) + 1e-6)), key


#: Rough and notched edges, a leak, debris, needle stubs, welds, redeposition, marks, bent
#: and broken windows, lamellae off the focal plane: everything whose texture a view could
#: anchor to its own pixels.
ALIGNED = {**PROFILE, **RICH, "edge_roughness_nm": 100.0, "edge_roughness_corr_um": 1.2,
           "edge_wall_cv": 0.3, "edge_wall_um": 0.3, "leak_fraction": 0.01,
           "leak_area_fraction": 0.3, "leak_period_um": 30.0, "lamella_count": [6, 6],
           "lamellae_per_post_max": 2, "window_broken_fraction": 0.3, "bend_fraction": 1.0,
           "lamella_phase": "SrTiO3", "edge_notch_nm": 200.0, "edge_notch_fraction": 0.1,
           "lamella_dz_um": [5.0, 20.0]}  # fmt: skip


def _aligned(w: FibHalfGrid, big: Grid, i0: int, j0: int, n: int) -> None:
    """A sub-view of ``big`` at the same pixels holds exactly what ``big`` holds there."""
    c = big.pixel_to_world(np.array([j0 + n / 2.0]), np.array([i0 + n / 2.0]))
    small = Grid(n, n, big.pixel_m, float(c[0][0]), float(c[1][0]), big.rotation_rad, big.mirror)
    mb, ms = w.render(big), w.render(small)
    sl = (slice(i0, i0 + n), slice(j0, j0 + n))
    np.testing.assert_allclose(ms.opaque, mb.opaque[sl], atol=1e-6)
    for key in set(mb.amounts) | set(ms.amounts):
        a = mb.amounts.get(key, np.zeros(big.shape))[sl].astype(np.float64)
        b = ms.amounts.get(key, np.zeros(small.shape)).astype(np.float64)
        tol = 1e-4 * max(float(a.max()), 1e-9)
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=tol, err_msg=key)
    big_w = {}
    for inst in mb.instances:
        img = np.zeros(big.nx * big.ny)
        img[inst.pixels] = inst.weights
        big_w[(inst.id, inst.cls)] = img.reshape(big.shape)[sl]
    for inst in ms.instances:
        img = np.zeros(small.nx * small.ny)
        img[inst.pixels] = inst.weights
        assert (inst.id, inst.cls) in big_w, inst.cls
        np.testing.assert_allclose(img.reshape(small.shape), big_w[(inst.id, inst.cls)],
                                   atol=1e-5, err_msg=inst.cls)  # fmt: skip


@pytest.mark.parametrize(("px", "rot", "mirror"), [(50e-9, 0.0, False), (87.5e-9, 0.7, True)])
def test_aligned_views_agree_exactly(px: float, rot: float, mirror: bool) -> None:
    """Two views at the same pixels, one inside the other at an integer offset, agree pixel
    for pixel: roughness, wedge width, leak and debris mottle are anchored in the world,
    and a weld pad or needle stub reaching past its lamella's silhouette is drawn even
    when the silhouette is out of the view."""
    w = FibHalfGrid(21, ALIGNED)
    for k, lam in enumerate(w.lamellae[:3]):
        c = lam.corners().mean(axis=0)
        big = Grid(600, 600, px, *c, rot, mirror)
        for i0, j0 in ((137, 211), (300, 5), (13, 401)):
            _aligned(w, big, i0, j0, 160)
        assert k < 3
    # the carrier: a post's root fillet, a wall corner (the leak) and a debris wisp
    for c, px2 in ((w._flank(1, 1.0, 2e-6)[0], 0.3e-6), ((1075e-6, 0.0), 1.25e-6)):
        _aligned(w, Grid(600, 600, px2, *c, rot, mirror), 300, 5, 160)
    for d in w.debris[:2]:
        _aligned(w, Grid(600, 600, 0.6e-6, *d["anchor"], rot, mirror), 137, 211, 160)


def test_a_weld_or_stub_past_the_silhouette_is_drawn_without_it() -> None:
    w = FibHalfGrid(21, dict(ALIGNED, needle_stub_um=[4.0, 4.0]))
    lam = next(L for L in w.lamellae if L.stub is not None)
    st = lam.stub
    # a view past the free end that holds part of the stub but none of the silhouette
    g = Grid(64, 64, 25e-9, st["x"] + 1.3 * st["r"] * lam.u[0], st["y"] + 1.3 * st["r"] * lam.u[1])
    mm = w.render(g)
    cls = {i.cls for i in mm.instances}
    assert "weld" in cls and "lamella" not in cls


@pytest.mark.parametrize(("rot", "mirror"), [(1.0, False), (2.4, True)])
def test_a_rotated_view_sees_the_same_objects(rot: float, mirror: bool) -> None:
    w = FibHalfGrid(11, RICH)
    lam = w.lamellae[1]
    c = (lam.anchor[0] + 0.4 * lam.reach * lam.u[0], lam.anchor[1] + 0.4 * lam.reach * lam.u[1])
    a = Grid(200, 200, 0.12e-6, *c)
    b = Grid(200, 200, 0.12e-6, *c, rotation_rad=rot, mirror=mirror)
    ma, mb = w.render(a), w.render(b)
    assert {(i.id, i.cls) for i in ma.instances} == {(i.id, i.cls) for i in mb.instances}
    r = 0.45 * a.fov_x_m
    for key in ma.amounts:
        tot = []
        for g, mm in ((a, ma), (b, mb)):
            j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
            x, y = g.pixel_to_world(j, i)
            tot.append(_open_total(mm, key, np.hypot(x - c[0], y - c[1]) < r))
        assert tot[1] == pytest.approx(tot[0], rel=0.03, abs=1e-6), key


# ---------------------------------------------------------------------------------------------
# geometry against the profile
# ---------------------------------------------------------------------------------------------


def _crossings(profile: np.ndarray, pixel: float, x0: float) -> np.ndarray:
    """World positions where a 1D coverage profile crosses 0.5 (linear between pixels)."""
    p = profile - 0.5
    k = np.flatnonzero(np.sign(p[:-1]) != np.sign(p[1:]))
    t = p[k] / (p[k] - p[k + 1])
    return x0 + (k + 0.5 + t) * pixel


def test_posts_disc_and_edge_sit_where_the_profile_puts_them() -> None:
    w = FibHalfGrid(0, dict(PROFILE, lamella_count=[0, 0], post_draft_deg=0.0))
    px = 0.5e-6
    for k, (x, width, height) in enumerate(PROFILE["posts"]):
        # a row across the post at mid-height: the edges at x -+ width / 2
        g = Grid(400, 1, px, x * 1e-6, 0.5 * height * 1e-6)
        mm = w.render(g)
        metal = np.zeros(g.nx)
        for inst in mm.instances:
            if inst.cls == "carrier":
                metal[inst.pixels] = inst.weights
        cr = _crossings(metal, px, g.center_x_m - g.fov_x_m / 2)
        assert cr.size == 2, k
        assert 0.5 * (cr[0] + cr[1]) == pytest.approx(x * 1e-6, abs=px)
        assert cr[1] - cr[0] == pytest.approx(width * 1e-6, abs=px)
        # and a column through it: the tip at its height (the narrow ones have no notch)
        if width < 80.0:
            g = Grid(1, 400, px, x * 1e-6, height * 1e-6)
            col = w.render(g).opaque.astype(np.float64).ravel()
            tip = _crossings(col, px, g.center_y_m - g.fov_y_m / 2)
            assert tip[-1] == pytest.approx(height * 1e-6, abs=2 * px)
    # the flat edge between posts 2 and 3 is y = 0
    g = Grid(1, 200, px, 0.0, 0.0)
    edge = _crossings(w.render(g).opaque.astype(np.float64).ravel(), px, -g.fov_y_m / 2)
    assert edge.size == 1 and edge[0] == pytest.approx(0.0, abs=px)
    # the rim: a radial row below the flat edge, from the disc's centre (0, c) at -40 deg
    r, c = 1498.5e-6, 110e-6
    th = math.radians(-40.0)  # above the bottom cut
    g = Grid(400, 1, px, r * math.cos(th), c + r * math.sin(th), th)
    rim = _crossings(w.render(g).opaque.astype(np.float64).ravel(), px, -g.fov_x_m / 2)
    assert rim.size == 1 and rim[0] == pytest.approx(0.0, abs=px)
    # the bottom cut at -1174 um
    g = Grid(1, 200, px, 0.0, -1174e-6)
    cut = _crossings(w.render(g).opaque.astype(np.float64).ravel(), px, -g.fov_y_m / 2)
    assert cut.size == 1 and cut[0] == pytest.approx(0.0, abs=px)


def test_draft_widens_the_root_and_wide_posts_carry_a_notch() -> None:
    w = FibHalfGrid(0, dict(PROFILE, lamella_count=[0, 0], post_draft_deg=3.0))
    px = 0.25e-6
    x, _, height = PROFILE["posts"][1]
    widths = {}
    for y in (0.2 * height, 0.8 * height):
        g = Grid(600, 1, px, x * 1e-6, y * 1e-6)
        cr = _crossings(w.render(g).opaque.astype(np.float64).ravel(), px, x * 1e-6 - g.fov_x_m / 2)
        widths[y] = cr[1] - cr[0]
    grow = 2 * 0.6 * height * 1e-6 * math.tan(math.radians(3.0))
    assert widths[0.2 * height] - widths[0.8 * height] == pytest.approx(grow, abs=2 * px)
    # the wide post's tip dips at its centre by the notch depth
    x, _, height = PROFILE["posts"][0]
    g = Grid(1, 400, px, x * 1e-6, height * 1e-6)
    col = w.render(g).opaque.astype(np.float64).ravel()
    tip = _crossings(col, px, height * 1e-6 - g.fov_y_m / 2)
    assert tip[-1] == pytest.approx((height - 15.0) * 1e-6, abs=2 * px)


def test_label_dots_and_the_numeral_are_through_holes() -> None:
    w = FibHalfGrid(0, dict(PROFILE, lamella_count=[0, 0]))
    d = w.dots
    assert d["x"].size == 10  # 1 + 2 + 3 + 4
    px = 0.5e-6
    for k in range(d["x"].size):
        g = Grid(96, 96, px, d["x"][k], d["y"][k])
        mm = w.render(g)
        marks = [i for i in mm.instances if i.cls == "label_mark"]
        assert len(marks) == 1 and marks[0].attrs["through"] == 1
        hole = float(marks[0].weights.sum()) * px * px  # where no metal is
        assert hole == pytest.approx(math.pi * (16e-6) ** 2, rel=0.005)
        assert float(mm.opaque[48, 48]) == 0.0
        assert marks[0].parent_id == next(i.id for i in mm.instances if i.cls == "carrier")
    # the "4": one filled glyph, as on the micrograph, vacuum through
    assert len(w.strokes) == 1
    g = Grid(200, 280, 2e-6, -589e-6, -575e-6)
    mm = w.render(g)
    mark = [i for i in mm.instances if i.cls == "label_mark"]
    assert [i.attrs["glyph"] for i in mark] == ["4"]
    area = float(mark[0].weights.sum()) * 4e-12
    x, y = w.strokes[0][:, 0], w.strokes[0][:, 1]
    want = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
    assert area == pytest.approx(want, rel=0.005)


def test_a_thin_pit_keeps_a_floor_of_metal() -> None:
    """A blind pit leaving less than the opaque thickness is open, its floor imaged at the
    residual thickness (a footprint), its label not a through-hole; a deep one is opaque."""
    base = dict(PROFILE, lamella_count=[0, 0], label_dot_kind="pit")
    thin = FibHalfGrid(0, dict(base, label_dot_residual_um=1.0))
    deep = FibHalfGrid(0, dict(base, label_dot_residual_um=8.0, opaque_um=3.0))
    d = thin.dots
    g = Grid(96, 96, 0.5e-6, d["x"][0], d["y"][0])
    mm = thin.render(g)
    assert float(mm.opaque[48, 48]) == 0.0
    assert float(mm.amounts["Cu"][48, 48]) == pytest.approx(1000.0, rel=1e-4)
    fp = [f for f in mm.footprints if 48 * 96 + 48 in set(f.pixels.tolist())]
    assert fp and float(fp[0].amounts["Cu"][list(fp[0].pixels).index(48 * 96 + 48)]) == (
        pytest.approx(1000.0, rel=1e-4)
    )
    mark = next(i for i in mm.instances if i.cls == "label_mark")
    assert mark.attrs["through"] == 0
    assert float(deep.render(g).opaque[48, 48]) == 1.0


def test_neighbouring_pits_share_an_overview_pixel_s_floor() -> None:
    """At an overview's pixel two thin pits a pixel apart both reach the pixel between them:
    it is the floor of one of them, never of both."""
    spec = dict(PROFILE, lamella_count=[0, 0], label_dot_kind="pit", label_dot_residual_um=1.0,
                label_dot_diameter_um=38.0, label_dot_pitch_um=55.0)  # fmt: skip
    w = FibHalfGrid(0, spec)
    d = w.dots
    floor = 1000.0 * spec["label_dot_residual_um"]
    for p, n in ((25e-6, 128), (40e-6, 96)):
        # a pixel centred between post 1's two pits (at x = -101 um, 90 um down)
        g = Grid(n, n, p, -101e-6 + 0.5 * p, -90e-6 + 0.5 * p)
        mm = w.render(g)
        check_map(mm, w.phases(), labels.VOCABULARY)  # footprints within a pixel's open part
        floors = [fp for fp in mm.footprints
                  if np.allclose(fp.amounts["Cu"], fp.coverage * floor, rtol=1e-5)]  # fmt: skip
        pix = np.concatenate([fp.pixels for fp in floors])
        assert np.unique(pix).size == pix.size  # one floor per pixel
        # ... though some of them lie within reach of two pits (no roughness: wedge + 0.75 px)
        cols, rows = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
        x, y = (a.ravel()[pix] for a in g.pixel_to_world(cols, rows))
        reach = 0.75 * g.pixel_m + spec.get("edge_wall_um", 0.2) * 1e-6
        hits = sum(np.hypot(x - d["x"][k], y - d["y"][k]) <= d["r"][k] + reach
                   for k in range(d["x"].size))  # fmt: skip
        assert np.any(hits >= 2)


def test_a_view_inside_a_hole_still_holds_its_label_mark() -> None:
    w = FibHalfGrid(0, dict(PROFILE, lamella_count=[0, 0]))
    d = w.dots
    mm = w.render(Grid(32, 32, 0.25e-6, d["x"][0], d["y"][0]))  # 8 um inside a 32 um hole
    assert float(mm.opaque.max()) == 0.0
    assert [i.cls for i in mm.instances] == ["label_mark"]


def test_wedge_pixels_hold_no_spread_out_amounts() -> None:
    """A band of the wedge whose pixel is all but opaque is opaque: no footprint carries
    thousands of nm over a sliver of open pixel (the amount maps stayed spiky)."""
    w = FibHalfGrid(1, {"lamella_count": [0, 0], "edge_roughness_nm": 100.0, "edge_wall_um": 0.3})
    for rot in (0.0, 0.3, 1.1):
        mm = w.render(Grid(256, 256, 40e-9, -450e-6, 0.0, rot))
        for fp in mm.footprints:
            op = mm.opaque.ravel()[fp.pixels]
            assert np.all(op < 1.0 - 0.99e-4)
        assert float(mm.amounts["Cu"].max()) <= 3000.0 * 1.001


def test_lamellae_hang_off_side_faces_and_reach_into_vacuum() -> None:
    w = FibHalfGrid(2, dict(RICH, lamella_count=[4, 4]))
    assert len(w.lamellae) >= 3
    for lam in w.lamellae:
        assert lam.side in ("left", "right")
        k = lam.post
        x_flank, normal = w._flank(k, 1.0 if lam.side == "right" else -1.0, lam.anchor[1])
        assert lam.anchor[0] == pytest.approx(x_flank[0], abs=1e-9)
        assert lam.u == pytest.approx(normal, abs=1e-9)  # perpendicular to the flank
        tip = np.array(lam.anchor) + lam.reach * np.array(lam.u)
        assert not w.inside(tip[0], tip[1])[0]  # its free end is in vacuum
        assert 0.45 <= lam.anchor[1] / float(w.posts["h"][k]) <= 0.9
    top = FibHalfGrid(2, dict(RICH, lamella_top_fraction=1.0))
    assert all(lam.side == "top" for lam in top.lamellae)


def test_lost_lamellae_leave_a_stub_and_broken_windows_a_hole() -> None:
    base = dict(RICH, lamella_count=[2, 2], window_count=[1, 1], lamella_cap_far_fraction=1.0)
    whole = FibHalfGrid(9, base)
    lost = FibHalfGrid(
        9, dict(base, lamella_missing_fraction=1.0, lamella_stub_fraction=[0.2, 0.2])
    )
    broken = FibHalfGrid(9, dict(base, window_broken_fraction=1.0, window_hole_fraction=[0.5, 0.5]))
    g = _flank_view(whole, 200, 20e-6)

    def area(w: FibHalfGrid, cls: str) -> float:
        return sum(float(i.weights.sum()) for i in w.render(g).instances if i.cls == cls)

    full = area(whole, "lamella")
    assert area(lost, "lamella") < 0.45 * full
    assert area(lost, "thin_window") == 0.0
    assert all(i.attrs["missing"] == 1 for i in lost.render(g).instances if i.cls == "lamella")
    assert 0.0 < area(broken, "thin_window") < area(whole, "thin_window")
    assert area(broken, "lamella") < full
    assert {i.attrs["broken"] for i in broken.render(g).instances if i.cls == "thin_window"} == {1}


def test_the_window_thickens_away_from_the_cap() -> None:
    spec = dict(RICH, lamella_count=[1, 1], window_count=[1, 1], curtain_fraction=0.0,
                window_steps=[0, 0], window_wedge_nm_per_um=[20.0, 20.0], window_nm=[50.0, 50.0],
                damage_ga_fraction=[0.01, 0.01], lamella_contamination_mean=0.0,
                redeposition_fraction=0.0, bend_fraction=0.0)  # fmt: skip
    w = FibHalfGrid(4, spec)
    lam = w.lamellae[0]
    win = lam.windows[0]
    s_mid = 0.5 * (win["s0"] + win["s1"])
    host = []
    for depth in (0.2 * win["length"], 0.5 * win["length"], 0.8 * win["length"]):
        q = lam.cap_band + depth
        # back from slab (s, q) to world: invert slab_coords along its unit vectors
        if lam.cap_edge == "far":
            u, v = lam.reach - q, s_mid
        elif lam.cap_edge == "top":
            u, v = s_mid, lam.extent / 2 - q
        else:
            u, v = s_mid, q - lam.extent / 2
        x = lam.anchor[0] + u * lam.u[0] + v * lam.v[0]
        y = lam.anchor[1] + u * lam.u[1] + v * lam.v[1]
        mm = w.render(Grid(3, 3, 10e-9, x, y))
        host.append(float(mm.amounts["Si"][1, 1]) + float(mm.amounts["Ga"][1, 1]))
    # 20 nm per um of depth from 50 nm under the cap (Ga stands in for host atoms 1:1)
    want = [50.0 + 20.0 * f * win["length"] * 1e6 for f in (0.2, 0.5, 0.8)]
    assert host == pytest.approx(want, rel=0.02)


@pytest.mark.parametrize(("count", "per_post"), [((4, 4), 1), ((8, 8), 2), ((3, 3), 2)])
def test_the_lamella_count_is_honoured(count: tuple[int, int], per_post: int) -> None:
    """Posts are drawn among those with room left, and a lamella that would crowd another on
    its face moves to the other flank or another height: the count drawn is the count
    placed, never more than ``lamellae_per_post_max`` on a post."""
    for seed in range(40):
        w = FibHalfGrid(seed, dict(RICH, lamella_count=list(count), lamellae_per_post_max=per_post))
        assert len(w.lamellae) == count[0], seed
        posts = [L.post for L in w.lamellae]
        assert max(posts.count(k) for k in set(posts)) <= per_post
        for a in w.lamellae:  # never two on one stretch of a face
            for b in w.lamellae:
                if a is not b and a.post == b.post and a.side == b.side:
                    assert abs(a.anchor[1] - b.anchor[1]) >= 0.5 * (a.extent + b.extent) + 0.99e-6


@pytest.mark.parametrize("far", [1.0, 0.0])
def test_only_the_window_flush_with_an_open_edge_is_open_to_it(far: float) -> None:
    """Two windows of a lamella milled out to its edge: the one flush with that edge has no
    wall there and its label names the edge; the other is walled on both sides and its label
    names none."""
    w = FibHalfGrid(4, {"lamella_count": [1, 1], "window_count": [2, 2],
                        "window_open_fraction": 1.0, "lamella_cap_far_fraction": far,
                        "lamella_right_fraction": 1.0, "lamella_missing_fraction": 0.0,
                        "window_broken_fraction": 0.0})  # fmt: skip
    L = w.lamellae[0]
    _, _, s0, s1, _ = L.slab()
    flush = ["low" if win["s0"] == pytest.approx(s0) else "high" if win["s1"] == pytest.approx(s1)
             else "" for win in L.windows]  # fmt: skip
    assert flush.count("") == 1 and max(flush) in ("low", "high")
    assert [win["open"] for win in L.windows] == flush
    g = Grid(256, 256, 1.4 * max(L.reach, L.extent) / 256, L.anchor[0] + 0.5 * L.reach * L.u[0],
             L.anchor[1] + 0.5 * L.reach * L.u[1])  # fmt: skip
    ids = [int(w.ids("window", L.index, k)[0]) for k in range(2)]
    got = {i.id: i.attrs["open_side"] for i in w.render(g).instances if i.cls == "thin_window"}
    assert [got[i] for i in ids] == flush


@pytest.mark.parametrize("side", ["left", "right", "top"])
def test_cap_and_open_edges_are_named_as_seen_on_the_carrier(side: str) -> None:
    """On either flank a cap labelled along the "top" edge lies toward the post's tip (up),
    and a window labelled open to the "high" long edge too: a left-flank lamella is named as
    the mirror image of a right-flank one. On a lamella
    standing on a tip (side "top") they lie on its left, as the module docstring says."""
    seen = set()
    for seed in range(8):
        for far in (0.0, 1.0):
            w = FibHalfGrid(seed, {"lamella_count": [1, 1], "lamella_cap_far_fraction": far,
                                   "lamella_right_fraction": float(side == "right"),
                                   "lamella_top_fraction": float(side == "top"),
                                   "lamella_angle_spread_deg": 0.0, "window_count": [1, 1],
                                   "window_open_fraction": 1.0, "window_broken_fraction": 0.0,
                                   "lamella_missing_fraction": 0.0})  # fmt: skip
            L = w.lamellae[0]
            assert L.side == side
            n = 256
            g = Grid(n, n, 2.4 * max(L.reach + L.overlap, L.extent) / n, *L.anchor)
            cols, rows = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
            X, Y = (a.ravel() for a in g.pixel_to_world(cols, rows))
            # the direction "top" and "high" name: up a flank, left (-x) on a tip
            T = -X if side == "top" else Y
            got = {i.cls: i for i in w.render(g).instances}
            # each instance's centroid that way of the lamella's (m)
            y = {c: float(np.average(T[i.pixels], weights=i.weights)) for c, i in got.items()}
            up = {c: v - y["lamella"] for c, v in y.items()}
            edge, opened = got["lamella"].attrs["cap_edge"], got["thin_window"].attrs["open_side"]
            if far:
                assert edge == "far" and opened in ("low", "high")
                assert (up["thin_window"] > 0.0) == (opened == "high")
            else:
                assert edge in ("top", "bottom") and opened == "high"  # the free end
                assert (up["pt_cap"] > 0.0) == (edge == "top")
            seen.add(opened if far else edge)
    assert seen == {"top", "bottom", "low", "high"}


def test_pinned_window_sizes_are_the_windows_drawn() -> None:
    w = FibHalfGrid(3, dict(RICH, lamella_count=[4, 4], window_width_um=[5.0, 5.0],
                            window_length_um=[6.0, 6.0], lamella_extent_um=[3.0, 3.0],
                            lamella_reach_um=[4.0, 4.0]))  # fmt: skip
    for L in w.lamellae:
        assert L.windows
        for win in L.windows:
            assert (win["s1"] - win["s0"]) == pytest.approx(5e-6)
            assert win["length"] == pytest.approx(6e-6)


def test_a_thinned_window_stays_thin_and_its_label_says_how_thin() -> None:
    """The wedge and the terraces together add at most ``window_rise_max_nm``; the terraces
    lie along one long edge; the label carries the thin end, the mean and the maximum."""
    spec = dict(RICH, lamella_count=[4, 4], window_count=[1, 2], window_steps=[3, 3],
                window_step_nm=[300.0, 300.0], window_wedge_nm_per_um=[30.0, 30.0],
                window_length_um=[10.0, 10.0], curtain_fraction=0.0,
                window_rise_max_nm=120.0)  # fmt: skip
    for seed in range(10):
        w = FibHalfGrid(seed, spec)
        for L in w.lamellae:
            for win in L.windows:
                rise = win["wedge"] * win["length"] * 1e6 + sum(nm for _, _, nm in win["steps"])
                assert rise <= 120.0 + 1e-6
                assert win["max_nm"] <= win["t0"] + 120.0 + 1e-6
                assert win["t0"] <= win["mean_nm"] <= win["max_nm"]
                edges = {e for e, _, _ in win["steps"]}
                assert len(edges) == 1  # one long edge
                assert all(wd <= 0.3 * (win["s1"] - win["s0"]) + 1e-12 for _, wd, _ in win["steps"])
    g = _flank_view(w, 200, 20e-6)
    for inst in w.render(g).instances:
        if inst.cls == "thin_window":
            a = inst.attrs
            assert a["thickness_nm"] <= a["mean_thickness_nm"] <= a["max_thickness_nm"]


def test_a_broken_window_is_labelled_by_the_material_left() -> None:
    """A window whose thin end broke out past the cap is labelled by what is left of it: its
    thin end, mean and thickest are those of the window from its hole's edge on."""
    spec = dict(RICH, lamella_count=[2, 2], window_broken_fraction=1.0,
                window_hole_fraction=[0.5, 0.8], curtain_fraction=0.0, window_steps=[0, 0],
                window_wedge_nm_per_um=[20.0, 20.0])  # fmt: skip
    n = 0
    for seed in range(4):
        w = FibHalfGrid(seed, spec)
        for L in w.lamellae:
            g = Grid(256, 256, 1.4 * max(L.reach, L.extent) / 256,
                     L.anchor[0] + 0.5 * L.reach * L.u[0], L.anchor[1] + 0.5 * L.reach * L.u[1])
            labels_ = {i.id: i.attrs for i in w.render(g).instances if i.cls == "thin_window"}
            for k, win in enumerate(L.windows):
                lo, hi = max(L.cap_band, win["hole"]), L.cap_band + win["length"]
                if not L.cap_band < win["hole"] < hi:
                    continue
                n += 1
                # the material left, finely sampled (a wedge without terraces or curtains)
                ss = np.linspace(win["s0"], win["s1"], 101)
                qq = np.linspace(lo, hi, 401)
                t = _window_nm(win, L.cap_band, ss[None, :], qq[:, None], (0.0, 0.0),
                               w.spec.window_min_nm)  # fmt: skip
                a = labels_[int(w.ids("window", L.index, k)[0])]
                assert a["broken"] == 1
                assert a["thickness_nm"] == pytest.approx(float(t.min()), abs=1e-6)
                assert a["thickness_nm"] > win["t0"] + 1.0  # the as-milled thin end broke out
                assert a["mean_thickness_nm"] == pytest.approx(float(t.mean()), rel=1e-6)
                assert float(t.min()) < a["max_thickness_nm"] <= float(t.max()) + 1e-9
    assert n >= 4


def test_windows_and_curtains_are_drawn_per_window() -> None:
    """Broken ends and curtains are each window's own draw (two windows of one lamella may
    differ)."""
    spec = dict(RICH, lamella_count=[8, 8], lamellae_per_post_max=2, window_count=[2, 2],
                window_broken_fraction=0.5, curtain_fraction=0.5)  # fmt: skip
    mixed_broken = mixed_curtain = 0
    for seed in range(10):
        for L in FibHalfGrid(seed, spec).lamellae:
            mixed_broken += (L.windows[0]["hole"] > 0) != (L.windows[1]["hole"] > 0)
            mixed_curtain += (L.windows[0]["curtain"] is None) != (L.windows[1]["curtain"] is None)
    assert mixed_broken > 0 and mixed_curtain > 0


def test_lamella_mass_is_area_averaged_at_every_pixel_size() -> None:
    """A whole lamella's host, cap and scan-mark material, integrated over a view, are the
    same at 10 nm and at 1.25 um pixels: each region's thickness at an edge pixel is its
    profile at the centroid of the pixel's part of each cell, and scan marks are clipped
    to the silhouette (no double counting of a partial pixel)."""
    spec = dict(RICH, lamella_count=[1, 1], window_broken_fraction=1.0, needle_stub_fraction=0.0,
                redeposition_fraction=0.0, lamella_contamination_mean=3.0, curtain_fraction=1.0,
                window_steps=[2, 2], bend_fraction=0.0, lamella_cap_far_fraction=0.0,
                debris_per_post=0.0)  # fmt: skip
    for seed in (1, 2, 3):
        w = FibHalfGrid(seed, spec)
        L = w.lamellae[0]
        x0, y0, x1, y1 = L.box()
        span = 1.2 * max(x1 - x0, y1 - y0) + 3e-6
        tot = []
        for px in (25e-9, 1.25e-6):
            n = math.ceil(span / px)
            mm = w.render(Grid(n, n, px, 0.5 * (x0 + x1), 0.5 * (y0 + y1)))
            tot.append({k: float(v.astype(np.float64).sum()) * px * px
                        for k, v in mm.amounts.items() if k != "Cu"})  # fmt: skip
        for key in tot[0]:
            rel = 0.05 if key == "hydrocarbon" else 0.01
            assert tot[1][key] == pytest.approx(tot[0][key], rel=rel), (seed, key)


# ---------------------------------------------------------------------------------------------
# physics at typical survey settings
# ---------------------------------------------------------------------------------------------

#: Detector responses of a plausible column.
_RESP = {
    "HAADF": StemResponse(gain_counts_per_e=50.0, read_noise_e=1.0, excess_f=1.2, fir_lag1=0.2),
    "DF-S": StemResponse(gain_counts_per_e=35.0, offset_counts=2403.0, read_noise_e=1.0,
                         excess_f=1.2, fir_lag1=0.39),
    "BF-S": StemResponse(gain_counts_per_e=1.0, offset_counts=5500.0, read_noise_e=40.0,
                         efficiency=0.0),
}  # fmt: skip


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    """A boolean mask shrunk by r pixels (Chebyshev): the interior of a region."""
    m = mask.copy()
    for _ in range(r):
        m[1:] &= m[:-1].copy()
        m[:-1] &= m[1:].copy()
        m[:, 1:] &= m[:, :-1].copy()
        m[:, :-1] &= m[:, 1:].copy()
    return m


def _optics(current_pa: float, dwell_us: float, pixel_m: float) -> StemOptics:
    return StemOptics(
        300e3, 30e-3, DETECTORS, current_a=current_pa * 1e-12, dwell_s=dwell_us * 1e-6,
        probe_sigma_m=1.5 * pixel_m,
    )  # fmt: skip


@pytest.mark.parametrize(("current_pa", "dwell_us"), [(15.0, 1.0), (63.0, 5.0)])
def test_a_survey_frame_reads_like_a_real_one(current_pa: float, dwell_us: float) -> None:
    """22.4 um / 256 px along a flank at 300 kV: DF-S reads
    vacuum bright (the bright-field disc lands on it) and bulk Cu at its baseline; HAADF
    reads bulk as dark as vacuum while the rim glows; the lamella's window is visible in
    HAADF at both ends of the survey dose."""
    w = FibHalfGrid(5, dict(RICH, leak_fraction=0.0, window_nm=[60.0, 150.0], debris_per_post=0.0))
    g = _flank_view(w, 256, 22.4e-6)
    optics = _optics(current_pa, dwell_us, g.pixel_m)
    v = _render_view(w, g, "STEM", optics, _RESP, np.random.default_rng(0))
    n0 = imaging.stem_electrons_per_pixel(optics)
    mat = v.material
    total = sum(a.astype(np.float64) for a in mat.amounts.values())
    bulk = _erode(mat.opaque > 0.999, 6)
    vac = _erode((mat.opaque < 1e-6) & (total < 1e-6), 6)
    assert bulk.sum() > 2000 and vac.sum() > 2000
    dfs, haadf = v.expected_e["DF-S"], v.expected_e["HAADF"]
    assert float(dfs[vac].mean()) == pytest.approx(0.886 * n0, rel=0.01)
    assert float(dfs[bulk].max()) < 1e-6 * n0
    assert float(v.counts["DF-S"][bulk].mean()) == pytest.approx(2403.0, abs=10.0)  # baseline
    assert float(v.counts["DF-S"][vac].mean()) > 2403.0 + 30.0 * 0.886 * n0  # vacuum bright
    # HAADF: bulk as dark as vacuum
    assert float(haadf[bulk].max()) < 1e-4 * n0 and float(haadf[vac].max()) < 1e-4 * n0
    # the rim glows: thin Cu at the edge sends electrons past 61 mrad
    edge = (mat.opaque > 0.02) & (mat.opaque < 0.98)
    assert float(haadf[edge].max()) > 0.05 * n0
    win = [i for i in v.instances if i.cls == "thin_window"]
    assert win and all(i.attrs["visible_HAADF"] == 1 for i in win)
    for cls in ("carrier", "lamella"):
        inst = next(i for i in v.instances if i.cls == cls)
        assert inst.attrs["visible_DF-S"] == 1, cls


def test_lm_320x_shows_the_window_in_tem_bright_field() -> None:
    """LM 320x (156 nm/px), a field a lamella is searched at: vacuum bright, Cu black, the window
    visible."""
    w = FibHalfGrid(5, dict(RICH, window_nm=[60.0, 150.0], lamella_phase="SrTiO3"))
    lam = w.lamellae[0]
    g = Grid(256, 256, 156e-9, *lam.anchor)
    optics = TemOptics(300e3, 5e-3, 2e-9, 0.05, 60e-6, lam.anchor, lens_mode="LM")
    cam = CameraResponse(gain_counts_per_e=100.0, offset_counts=50.0, read_noise_e=1.0,
                         psf_sigma_px=1.0, quant_step=16.0, clip_max=65520.0, excess_f=1.5)  # fmt: skip
    v = _render_view(w, g, "TEM", optics, cam, np.random.default_rng(1))
    bf = v.expected_e["BF"]
    total = sum(a.astype(np.float64) for a in v.material.amounts.values())
    vac = _erode((v.material.opaque < 1e-6) & (total < 1e-6), 3)
    bulk = _erode(v.material.opaque > 0.999, 3)
    lit = imaging.illumination_profile(g, optics) > 0.999
    assert float(bf[vac & lit].mean()) > 100.0
    assert float(bf[bulk].max()) < 1e-6 * float(bf[vac & lit].mean())
    win = [i for i in v.instances if i.cls == "thin_window"]
    assert win and all(i.attrs["visible_BF"] == 1 for i in win)


def _rim_excess(w: FibHalfGrid, pixel: float, n: int, rot: float) -> dict[str, float]:
    """The signal a straight edge's wedge adds, per metre of edge: the integrated signal
    less a sharp step's (vacuum over half the view: the edge runs through its centre)."""
    g = Grid(n, n, pixel, -450e-6, 0.0, rot)
    mm = w.render(g)
    ph = w.phases()
    o = StemOptics(300e3, 30e-3, DETECTORS, current_a=1.602176634e-13, dwell_s=1e-6)
    s = imaging.stem_expected(mm, o, phases=ph)
    t_opt = TemOptics(300e3, 11.8e-3, 1e-9, 1.0, 1e-3, (-450e-6, 0.0))
    t = imaging.tem_expected(mm, t_opt, phases=ph) / imaging.tem_electrons_per_pixel(t_opt, g)
    half = 0.5 * g.fov_x_m * g.fov_y_m
    length = g.fov_x_m / max(abs(math.cos(rot)), abs(math.sin(rot)))
    imgs = {"HAADF": s["HAADF"], "DF-S": s["DF-S"], "TEM": t}
    out = {}
    for k, img in imgs.items():
        img = img.astype(np.float64)
        vac = float(img[mm.opaque == 0].max()) if k != "HAADF" else 0.0  # the vacuum's level
        out[k] = (float(img.sum()) * pixel**2 - vac * half) / length
    return out


def test_a_rim_narrower_than_a_pixel_keeps_its_signal() -> None:
    """The wedge's banded footprints: the signal a 0.2 um rim adds per unit length is the
    same at 5 nm, 87.5 nm, 1.25 um and 6 um pixels (within 10 %), where imaging its area
    average was 1.4-3x too bright in HAADF and up to 50x too dark in DF-S."""
    w = FibHalfGrid(1, {"lamella_count": [0, 0], "edge_roughness_nm": 0.0, "label_dots": [],
                        "edge_wall_um": 0.2})  # fmt: skip
    rows = [_rim_excess(w, *case) for case in ((5e-9, 256, 0.0), (87.5e-9, 256, 0.3),
                                                (1.25e-6, 64, 0.0), (6e-6, 32, 0.2))]  # fmt: skip
    for key in rows[0]:
        vals = np.array([r[key] for r in rows])
        assert np.ptp(vals) <= 0.1 * np.abs(vals).max(), (key, vals)
    assert rows[0]["HAADF"] > 0.0  # the rim glows


# ---------------------------------------------------------------------------------------------
# imaging of footprints
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("opaque", [0.0, 0.4])
def test_a_footprint_is_imaged_at_its_own_thickness(opaque: float) -> None:
    """A pixel half covered by 300 nm of Cu images as the mean of the vacuum's and the
    Cu's signals, not as 150 nm of Cu; a known opaque share scales both."""
    g = Grid(3, 1, 50e-9)
    amounts = {"Cu": np.array([[150.0, 300.0, 0.0]], dtype=np.float32)}
    op = np.array([[opaque, 0.0, 0.0]], dtype=np.float32)
    fp = Footprint(np.array([0]), np.array([0.5], dtype=np.float32),
                   {"Cu": np.array([150.0], dtype=np.float32)})  # fmt: skip
    mm = CompactMaterialMap(g, amounts, op, [], footprints=[fp])
    stem = imaging.stem_expected(mm, StemOptics(300e3, 30e-3, DETECTORS), phases=("Cu",))
    tem_o = TemOptics(300e3, 11.8e-3, 1e-9, 1.0, 1e-3)
    tem = imaging.tem_expected(mm, tem_o, phases=("Cu",))
    for img in [*stem.values(), tem]:
        want = (1.0 - opaque) * 0.5 * (img[0, 1] + img[0, 2])
        assert img[0, 0] == pytest.approx(want, rel=1e-5, abs=1e-9)
    flat = CompactMaterialMap(g, amounts, op, [])
    haadf = imaging.stem_expected(flat, StemOptics(300e3, 30e-3, DETECTORS), phases=("Cu",))
    assert haadf["HAADF"][0, 0] != pytest.approx(stem["HAADF"][0, 0], rel=0.05)


def test_bend_contours_leave_the_tem_image_only_past_the_acceptance() -> None:
    g = Grid(2, 1, 50e-9)
    amounts = {"Si": np.array([[100.0, 100.0]], dtype=np.float32)}
    fp = Footprint(np.array([0]), np.array([1.0], dtype=np.float32),
                   {"Si": np.array([100.0], dtype=np.float32)},
                   (np.array([0.5], dtype=np.float32), 0.3135e-9))  # fmt: skip
    mm = CompactMaterialMap(g, amounts, np.zeros((1, 2), np.float32), [], footprints=[fp])
    bragg = scattering.wavelength_a(300e3) * 1e-10 / 0.3135e-9  # ~6.3 mrad
    small = imaging.tem_expected(mm, TemOptics(300e3, 0.5 * bragg, 1e-9, 1.0, 1e-3), phases=("Si",))
    large = imaging.tem_expected(mm, TemOptics(300e3, 2.0 * bragg, 1e-9, 1.0, 1e-3), phases=("Si",))
    assert small[0, 0] == pytest.approx(0.5 * small[0, 1], rel=1e-5)
    assert large[0, 0] == pytest.approx(large[0, 1], rel=1e-5)
    stem = imaging.stem_expected(mm, StemOptics(300e3, 30e-3, DETECTORS), phases=("Si",))
    for img in stem.values():
        assert img[0, 0] == pytest.approx(img[0, 1], rel=1e-5)
    # with an open share, contours still show when the acceptance passes the reflection
    fp3 = fp._replace(bragg=(fp.bragg[0], fp.bragg[1], 0.4))
    mm3 = CompactMaterialMap(g, amounts, np.zeros((1, 2), np.float32), [], footprints=[fp3])
    wide, narrow = (TemOptics(300e3, f * bragg, 1e-9, 1.0, 1e-3) for f in (2.0, 0.5))
    open_ = imaging.tem_expected(mm3, wide, phases=("Si",))
    assert open_[0, 0] == pytest.approx((1.0 - 0.5 * 0.4) * open_[0, 1], rel=1e-5)
    shut = imaging.tem_expected(mm3, narrow, phases=("Si",))
    assert shut[0, 0] == pytest.approx(0.5 * shut[0, 1], rel=1e-5)


def test_a_bent_window_shows_a_star_of_contours_without_an_aperture() -> None:
    """A dome's contours: bands along the reflections' directions round its centre, in TEM
    bright field with a small aperture and (weaker, ``bend_open_fraction``) with none."""
    spec = dict(RICH, lamella_count=[1, 1], window_count=[1, 1], bend_fraction=1.0,
                bend_model="procedural",
                lamella_phase="SrTiO3", bend_strength=[0.5, 0.5], bend_period_um=[1.0, 1.0],
                bend_width_fraction=[0.2, 0.2], bend_open_fraction=0.5, curtain_fraction=0.0,
                window_steps=[0, 0], window_wedge_nm_per_um=[0.0, 0.0], window_width_um=[5.0, 5.0],
                window_length_um=[6.0, 6.0], lamella_contamination_mean=0.0)  # fmt: skip
    w = FibHalfGrid(2, spec)
    L = w.lamellae[0]
    b = L.bend
    assert b is not None and b["directions"] == 4
    # the dome's centre in world, and a view of the window round it
    if L.cap_edge == "far":
        u, v = L.reach - b["qc"], b["sc"]
    elif L.cap_edge == "top":
        u, v = b["sc"], L.extent / 2 - b["qc"]
    else:
        u, v = b["sc"], b["qc"] - L.extent / 2
    cx = L.anchor[0] + u * L.u[0] + v * L.v[0]
    cy = L.anchor[1] + u * L.u[1] + v * L.v[1]
    g = Grid(128, 128, 20e-9, cx, cy)
    mm = w.render(g)
    win = next(i for i in mm.instances if i.cls == "thin_window")
    inside = win.pixels[win.weights > 0.999]  # the window's own pixels (no frame, no wall)
    assert inside.size > 2000
    depth = {}
    for name, acc in (("aperture", 3e-3), ("none", 30e-3)):
        o = TemOptics(300e3, acc, 1e-9, 1.0, 1e-3, (cx, cy))
        img = imaging.tem_expected(mm, o, phases=w.phases()).astype(np.float64).ravel()[inside]
        depth[name] = 1.0 - float(np.percentile(img, 1) / np.percentile(img, 99))
    # a uniform window varies only by its contours: up to the strength (0.5) with an
    # aperture, about half as deep without one
    assert 0.3 < depth["aperture"] < 0.55
    assert 0.3 * depth["aperture"] < depth["none"] < 0.7 * depth["aperture"]


def test_a_lamella_off_the_focal_plane_is_blurred_in_stem_only() -> None:
    """``lamella_dz_um``: the STEM probe at the lamella's height is a disc of radius alpha dz,
    so its silhouette's edge widens by about that and its signal is conserved; a TEM view
    is unchanged."""
    base = dict(RICH, lamella_count=[1, 1], needle_stub_fraction=0.0,
                lamella_contamination_mean=0.0, redeposition_fraction=0.0,
                lamella_cap_far_fraction=1.0)  # fmt: skip
    sharp = FibHalfGrid(4, base)
    blur = FibHalfGrid(4, dict(base, lamella_dz_um=[20.0, 20.0]))
    L = sharp.lamellae[0]
    tip = np.array(L.anchor) + 0.8 * L.reach * np.array(L.u)
    g = Grid(256, 256, 50e-9, *tip)
    o = StemOptics(300e3, 30e-3, DETECTORS, current_a=40e-12, dwell_s=1e-6)
    ms, mb = sharp.render(g), blur.render(g)
    assert len(mb.layers) == 1 and not ms.layers
    assert mb.layers[0].dz_m == pytest.approx(20e-6)
    a = imaging.stem_expected(ms, o, phases=sharp.phases())["DF-S"].astype(np.float64)
    b = imaging.stem_expected(mb, o, phases=blur.phases())["DF-S"].astype(np.float64)
    assert b.sum() == pytest.approx(a.sum(), rel=0.01)  # the disc spreads, never removes

    # the free end's edge: its 10-90 % width along u, sharp and blurred (a 0.6 um disc)
    def width(img: np.ndarray) -> float:
        t = np.linspace(-1.5e-6, 1.5e-6, 301)
        x = L.anchor[0] + (L.reach + t) * L.u[0]
        y = L.anchor[1] + (L.reach + t) * L.u[1]
        col, row = g.world_to_pixel(x, y)
        prof = img[np.clip(row.astype(int), 0, 255), np.clip(col.astype(int), 0, 255)]
        lo, hi = prof[:20].mean(), prof[-20:].mean()  # the cap, then vacuum
        f = (prof - lo) / (hi - lo)
        return float(t[np.argmax(f > 0.9)] - t[np.argmax(f > 0.1)])

    assert width(a) < 0.15e-6 and width(b) > 0.4e-6
    t = TemOptics(300e3, 5e-3, 1e-9, 1.0, 1e-3, tuple(tip))
    np.testing.assert_allclose(
        imaging.tem_expected(mb, t, phases=blur.phases()),
        imaging.tem_expected(ms, t, phases=sharp.phases()), rtol=1e-5, atol=1e-9,
    )


# ---------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------


def test_the_hierarchy_is_carrier_post_lamella_parts() -> None:
    w = FibHalfGrid(5, dict(PROFILE, **RICH))
    seen = set()
    for k in range(len(w.lamellae)):
        mm = w.render(_flank_view(w, 200, 20e-6, k=k))
        by_id = {i.id: i for i in mm.instances}
        for inst in mm.instances:
            parent = by_id.get(inst.parent_id)
            pc = None if parent is None else parent.cls
            seen.add((inst.cls, pc))
            want = {
                "carrier": {None}, "post": {"carrier"}, "label_mark": {"carrier"},
                "lamella": {"post"}, "thin_window": {"lamella"}, "pt_cap": {"lamella"},
                "weld": {"lamella"}, "redeposition": {"lamella"},
                "contamination": {"lamella", None},
            }[inst.cls]  # fmt: skip
            assert pc in want, (inst.cls, pc)
    assert {("lamella", "post"), ("thin_window", "lamella"), ("pt_cap", "lamella")} <= seen


def _square(grid: Grid, i0: int, i1: int, j0: int, j1: int) -> np.ndarray:
    rows, cols = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
    return (rows * grid.nx + cols).ravel().astype(np.int64)


@pytest.mark.parametrize(("window_level", "visible"), [(100.0, 0), (60.0, 1), (20.0, 0)])
def test_a_window_is_judged_against_the_vacuum_beside_its_lamella(
    window_level: float, visible: int
) -> None:
    """A window that reads like vacuum is invisible however much it differs from its
    frame (the question is whether a model can tell thin material from a hole), and one
    that reads like its frame is invisible however much it differs from vacuum (is it a
    window at all?): the lower of the two scores; a cap is judged against the lamella."""
    g = Grid(60, 60, 50e-9)
    lam = _square(g, 10, 50, 10, 50)
    win = _square(g, 25, 45, 20, 40)
    cap = _square(g, 10, 14, 10, 50)
    img = np.full(g.shape, 100.0)  # vacuum
    img.ravel()[lam] = 20.0  # the frame
    img.ravel()[cap] = 20.0  # a cap that reads like the frame
    img.ravel()[win] = window_level
    insts = [
        Instance(1, 0, "lamella", {}, lam, np.ones(lam.size, np.float32)),
        Instance(2, 1, "thin_window", {}, win, np.ones(win.size, np.float32)),
        Instance(3, 1, "pt_cap", {}, cap, np.ones(cap.size, np.float32)),
    ]
    ch = labels.Channel(img.astype(np.float32), np.full(g.shape, 100.0, np.float32))
    labels.visibility(insts, g, {"X": ch})
    assert insts[0].attrs["visible_X"] == 1  # the lamella against vacuum
    assert insts[1].attrs["visible_X"] == visible
    assert insts[2].attrs["visible_X"] == 0  # the cap against the frame
    assert math.isfinite(insts[1].attrs["snr_X"])


def test_a_window_in_a_view_without_vacuum_is_judged_against_its_frame() -> None:
    """At window-inspection magnification the lamella fills the view: the window keeps a
    verdict (against its frame) instead of -1."""
    g = Grid(60, 60, 50e-9)
    lam = _square(g, 0, 60, 0, 60)
    win = _square(g, 20, 40, 20, 40)
    img = np.full(g.shape, 20.0)
    img.ravel()[win] = 60.0
    insts = [
        Instance(1, 0, "lamella", {}, lam, np.ones(lam.size, np.float32)),
        Instance(2, 1, "thin_window", {}, win, np.ones(win.size, np.float32)),
    ]
    ch = labels.Channel(img.astype(np.float32), np.full(g.shape, 100.0, np.float32))
    labels.visibility(insts, g, {"X": ch})
    assert insts[0].attrs["visible_X"] == -1  # nothing to tell the lamella from
    assert insts[1].attrs["visible_X"] == 1 and math.isfinite(insts[1].attrs["snr_X"])


def test_own_contrast_scores_what_an_instance_adds_itself() -> None:
    """A mark on a structured background (half on a bright cap, half on a dark frame) is
    scored by the contrast it adds itself: none, invisible, however different its ring."""
    g = Grid(60, 60, 50e-9)
    lam = _square(g, 10, 50, 10, 50)
    cap = _square(g, 10, 30, 10, 50)
    mark = _square(g, 22, 34, 24, 36)  # straddles the cap's edge, two thirds on the cap
    img = np.full(g.shape, 100.0)
    img.ravel()[lam] = 20.0
    img.ravel()[cap] = 80.0
    for added, visible in ((0.0, 0), (6.0, 1)):
        insts = [
            Instance(1, 0, "lamella", {}, lam, np.ones(lam.size, np.float32)),
            Instance(2, 1, "pt_cap", {}, cap, np.ones(cap.size, np.float32)),
            Instance(3, 1, "contamination", {}, mark, np.ones(mark.size, np.float32)),
        ]
        im = img.copy()
        im.ravel()[mark] += added
        ch = labels.Channel(im.astype(np.float32), np.full(g.shape, 4.0, np.float32))
        labels.visibility(insts, g, {"X": ch}, own_contrast={3: {"X": np.full(mark.size, added)}})
        assert insts[2].attrs["visible_X"] == visible, added
    # without it, the cap's edge is credited to the mark
    insts = [
        Instance(1, 0, "lamella", {}, lam, np.ones(lam.size, np.float32)),
        Instance(2, 1, "pt_cap", {}, cap, np.ones(cap.size, np.float32)),
        Instance(3, 1, "contamination", {}, mark, np.ones(mark.size, np.float32)),
    ]
    ch = labels.Channel(img.astype(np.float32), np.full(g.shape, 4.0, np.float32))
    labels.visibility(insts, g, {"X": ch})
    assert insts[2].attrs["snr_X"] > 5.0


@pytest.mark.parametrize("mode", ["STEM", "TEM"])
def test_deposits_made_of_nothing_are_invisible(mode: str) -> None:
    """The null test of the labels: scan marks, redeposition and weld pads of ~no material
    on lamellae are invisible (their own contrast is ~0), whatever cap, frame or window
    edge they straddle; with their real material some are visible."""
    null = dict(RICH, contamination_nm=[0.001, 0.001], redeposition_nm=[0.001, 0.001],
                weld_um=[1e-6, 1e-6], needle_stub_fraction=0.0, debris_per_post=0.0,
                lamella_contamination_mean=4.0, contamination_size_um=[1.0, 3.0])  # fmt: skip
    seen = 0
    for seed in range(4):
        w = FibHalfGrid(seed, null)
        for k in range(len(w.lamellae)):
            g = _flank_view(w, 128, 12e-6, k=k)
            if mode == "STEM":
                o = _optics(63.0, 5.0, g.pixel_m)
                v = _render_view(w, g, "STEM", o, _RESP, np.random.default_rng(0))
            else:
                o = TemOptics(300e3, 5e-3, 2e-9, 0.5, 30e-6, (g.center_x_m, g.center_y_m))
                cam = CameraResponse(gain_counts_per_e=10.0, read_noise_e=1.0)
                v = _render_view(w, g, "TEM", o, cam, np.random.default_rng(0))
            for inst in v.instances:
                if inst.cls in ("contamination", "redeposition", "weld"):
                    assert inst.own is not None
                    seen += 1
                    for ch in v.counts:
                        assert inst.attrs[f"visible_{ch}"] == 0, (inst.cls, ch, inst.attrs)
    assert seen >= 10


# ---------------------------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_render_cost_at_512() -> None:
    """Target <= 40 ms per 512^2 view at 5 um .. 3 mm (one core); reported, and bounded at
    about twice the cost at rest, scaled by the machine's load (``_timing``)."""
    # the measured profile, four lamellae, a rough edge and a leak
    spec = dict(PROFILE, lamella_count=[4, 4], leak_fraction=0.005, edge_roughness_nm=100.0)
    w = FibHalfGrid(7, spec)
    lam = w.lamellae[0]
    times = {}
    clock = Clock()
    for fov, c in ((5e-6, lam.anchor), (50e-6, lam.anchor), (500e-6, (0.0, -100e-6)),
                   (3e-3, (0.0, -500e-6))):  # fmt: skip
        g = Grid(512, 512, fov / 512, *c, rotation_rad=0.3)
        w.render(g)
        times[fov] = 1e3 * float(np.median([clock.time(w.render, g) for _ in range(5)]))
    print("render ms at 512^2:", {f"{k * 1e6:g} um": round(v, 1) for k, v in times.items()})
    clock.check(max(times.values()), 55.0, "fib_half_grid, slowest field's median")
    # a post's root fillet at 1 um / 1024^2 (wide wedge, rough edge): its arcs are found
    # in one pass each, not chord by chord (that took 2-28 s)
    corner = FibHalfGrid(1, {"edge_wall_um": 1.0, "edge_roughness_nm": 300.0,
                             "lamella_count": [0, 0], "post_root_fillet_um": 5.0,
                             "edge_wall_cv": 0.5, "opaque_um": 8.0})  # fmt: skip
    x = float(corner.posts["x"][2] + corner.posts["hw0"][2])
    g = Grid(1024, 1024, 1e-6 / 1024, x + 1.5e-6, 1.5e-6, 0.3)
    corner.render(g)
    ms = 1e3 * clock.time(corner.render, g)
    clock.check(ms, 510.0, "root fillet, 1 um at 1024^2")


# ---------------------------------------------------------------------------------------------
# debris labels
# ---------------------------------------------------------------------------------------------


def test_a_debris_wisp_is_labelled_where_it_holds_its_label_fraction() -> None:
    """A wisp claims exactly the pixels holding ``debris_label_fraction`` (a quarter
    by default) of its thickness at the flank, and a view of its faint
    tail alone gives it no label: the labels' rule for objects under half a pixel once let
    such a tail (a few hundredths of a nm of a-C) claim a patch of what reads as vacuum."""
    w = FibHalfGrid(9, {"debris_per_post": 3.0, "debris_nm": [20.0, 20.0],
                        "debris_size_um": [60.0, 60.0], "lamella_count": [0, 0]})  # fmt: skip
    d = w.debris[0]
    iid = int(w.ids("debris", d["post"], d["slot"])[0])

    def at(frac: float) -> tuple[MaterialMap, Grid]:
        x = d["anchor"][0] + frac * d["size"] * d["u"][0]
        y = d["anchor"][1] + frac * d["size"] * d["u"][1]
        g = Grid(128, 128, 0.1e-6, x, y)
        return w.render(g), g

    m, g = at(0.15)
    inst = next(i for i in m.instances if i.id == iid)
    own = np.asarray(inst.own["a-C"], np.float64)
    wts = np.asarray(inst.weights, np.float64)
    # weights are the open share times the thickness ramp; where the post is not, they are
    # 1/2 exactly at a quarter of the flank's thickness
    open_px = np.asarray(m.opaque, np.float64).ravel()[inst.pixels] == 0.0
    claim = labels.instance_map(m.instances, g).ravel()[inst.pixels] == iid
    assert np.all((wts[open_px] >= 0.5) == (own[open_px] >= 0.25 * d["nm"] - 1e-9))
    assert claim.any() and np.all(own[claim] >= 0.25 * d["nm"] * 0.999)
    # the tail: material, but nothing labelled
    m, g = at(0.97)
    t = np.asarray(m.amounts["a-C"], np.float64)
    assert 0.0 < t.max() < 0.25 * d["nm"]  # (another wisp of the post may reach in too)
    assert not any(i.id == iid for i in m.instances)
    with pytest.raises(ValueError, match="debris_label_fraction"):
        FibHalfGrid(9, {"debris_label_fraction": 0.0})


def test_a_window_may_thin_away_from_its_cap_down_to_its_floor() -> None:
    """A lamella may thin away from its cap (DESIGN §3.38): a negative wedge is accepted,
    and the window never goes below ``window_min_nm``."""
    spec = {"lamella_count": [1, 1], "lamella_missing_fraction": 0.0, "window_count": [1, 1],
            "window_length_um": [5.4, 5.4], "window_steps": [0, 0], "curtain_fraction": 0.0,
            "window_broken_fraction": 0.0, "window_nm": [175.0, 175.0],
            "window_wedge_nm_per_um": [-30.0, -30.0], "window_min_nm": 20.0}  # fmt: skip
    w = FibHalfGrid(3, spec)
    win = w.lamellae[0].windows[0]
    assert win["wedge"] == pytest.approx(-30.0)
    from autoacem_scene.worlds.fib_half_grid import _window_nm

    depth_um = np.array([0.0, 2.0, 5.4])
    qc = w.lamellae[0].cap_band + depth_um * 1e-6
    t = _window_nm(win, w.lamellae[0].cap_band, np.full(3, win["s0"]), qc, (1e-9, 1e-9), 20.0)
    assert t[0] == pytest.approx(175.0) and t[1] == pytest.approx(115.0) and t[2] == 20.0
    with pytest.raises(ValueError, match="window_wedge_nm_per_um"):
        FibHalfGrid(3, dict(spec, window_wedge_nm_per_um=[-10.0, -30.0]))
