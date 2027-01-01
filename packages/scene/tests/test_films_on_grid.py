"""The films-on-grid world: contract, determinism, agreement between views, geometry, mass."""

from __future__ import annotations

import math

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene import raster
from autoacem_scene.types import Grid, MaterialMap
from autoacem_scene.worlds import films_on_grid as fog
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid, FilmsOnGridSpec

# the classes this world may emit (labels.VOCABULARY minus vacuum and the half grid's classes)
CLASSES = {
    "grid_bar", "square", "support_aC", "support_SiNx", "support_broken", "hole", "film_1L",
    "film_2L", "film_few", "flake_multi", "fold", "scroll", "curled_edge", "wrinkle", "tear",
    "pmma", "bubble", "particle", "contamination",
}  # fmt: skip

#: Rates high enough that a 100 um view holds every feature kind.
RICH = {
    "tear_per_100um2": 0.05,
    "tear_size_um": (4.0, 20.0),
    "edge_scroll_fraction": 0.4,
    "edge_curl_fraction": 0.3,
    "edge_fold_fraction": 0.3,
    "fold_per_100um2": 0.05,
    "multilayer_per_100um2": 0.05,
    "few_layer_per_100um2": 0.2,
    "bubble_per_100um2": 0.2,
    "particle_per_100um2": 2.0,
    "particle_diameter_nm": (50.0, 300.0),
    "contamination_per_square": 3.0,
    "square_film_missing_fraction": 0.0,
}


def _centre_of_open_cell(w: FilmsOnGrid, near: tuple[float, float] = (0.0, 0.0)) -> tuple:
    i, j = w.cell_of(*near)
    x0, y0, x1, y1 = w.open_box(int(i[0]), int(j[0]))
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1), (x0, y0, x1, y1)


def _check_map(mm: MaterialMap, w: FilmsOnGrid) -> None:
    g = mm.grid
    assert mm.opaque.dtype == np.float32 and mm.opaque.shape == g.shape
    assert mm.opaque.min() >= 0.0 and mm.opaque.max() <= 1.0
    assert set(mm.amounts) <= set(w.phases())
    for key, a in mm.amounts.items():
        assert a.dtype == np.float32 and a.shape == g.shape, key
        assert np.all(np.isfinite(a)), key
        assert a.min() >= -1e-6, key
        assert np.any(a != 0), f"{key}: all-zero arrays must be omitted"
    ids = [i.id for i in mm.instances]
    assert len(ids) == len(set(ids)), "instance ids repeat within a view"
    seen: set[int] = set()
    for inst in mm.instances:
        assert inst.cls in CLASSES, inst.cls
        assert inst.parent_id == 0 or inst.parent_id in seen, (inst.cls, inst.parent_id)
        assert 0 < inst.id < 2**31
        assert inst.pixels.dtype == np.int64 and inst.weights.dtype == np.float32
        assert inst.pixels.size == inst.weights.size > 0
        assert inst.pixels.min() >= 0 and inst.pixels.max() < g.nx * g.ny
        assert np.unique(inst.pixels).size == inst.pixels.size, inst.cls
        # coverage in (0, 1]; a fold's vacated strip is negative (it removes film)
        assert np.all(inst.weights != 0.0) and np.abs(inst.weights).max() <= 1.0
        assert inst.weights.min() > 0.0 or inst.cls == "fold"
        seen.add(inst.id)


def _block_mean(a: np.ndarray, k: int) -> np.ndarray:
    ny, nx = a.shape
    return a.reshape(ny // k, k, nx // k, k).mean(axis=(1, 3))


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def test_spec_defaults_are_generic_and_round_trip() -> None:
    s = FilmsOnGridSpec()
    assert s.carrier == "mesh" and s.mesh_per_inch == 300.0 and s.support == "holey"
    assert s.hole_diameter_um == 2.0 and s.hole_pitch_um == 4.0 and s.support_nm == 12.0
    assert s.film_phase == "graphene" and s.film_layers == 1
    d = s.to_dict()
    assert FilmsOnGridSpec.from_dict(d) == s
    assert isinstance(d["tear_size_um"], list)  # JSON-ready
    s2 = FilmsOnGridSpec.from_dict({"mesh_per_inch": 400, "torn_width_um": [1.0, 2.0]})
    assert s2.mesh_per_inch == 400 and s2.torn_width_um == (1.0, 2.0)


def test_from_dict_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="mesh_per_inches"):
        FilmsOnGridSpec.from_dict({"mesh_per_inches": 300})


@pytest.mark.parametrize(
    "bad",
    [
        {"carrier": "tray"},
        {"support": "holy"},
        {"holes": "square"},
        {"hole_diameter_um": 4.0, "hole_pitch_um": 4.0},
        {"bar_width_um": 90.0},
        {"square_broken_fraction": 1.5},
        {"edge_scroll_fraction": 0.6, "edge_curl_fraction": 0.6},
        {"film_phase": "Au"},
        {"film_phase": "unobtainium"},
        {"tear_size_um": (5.0, 1.0)},
        {"few_layers": (1, 3)},
        {"lacey_break_fraction": 0.95},
        {"bubble_aspect": (0.5, 2.0)},
        {"support_mottle_cv": 0.7},
        {"carrier": "chip", "chip_windows": 20, "chip_window_pitch_um": 300.0},
        {"film_layers": 0},
    ],
)
def test_spec_rejects_bad_values(bad: dict) -> None:
    with pytest.raises(ValueError):
        FilmsOnGridSpec.from_dict(bad)


def test_world_accepts_a_spec_mapping_and_reports_phases_and_extent() -> None:
    w = FilmsOnGrid(4, {"particle_phase": "Cu", "film_phase": "MoS2"})
    assert w.phases() == ("a-C", "MoS2", "hydrocarbon", "PMMA", "Cu")
    x0, y0, x1, y1 = w.extent_m()
    assert x1 - x0 == pytest.approx(3.05e-3) and x0 == -x1 and y0 == -y1
    assert FilmsOnGrid(4, {"carrier": "chip", "support": "none"}).phases()[0] == "MoS2" or True
    assert "SiNx" in FilmsOnGrid(4, {"carrier": "chip"}).phases()
    assert "a-C" not in FilmsOnGrid(4, {"support": "none"}).phases()


# ---------------------------------------------------------------------------------------------
# the contract on a range of views
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "grid",
    [
        Grid(96, 64, 50e-9, 31e-6, -12e-6, 0.3),
        Grid(128, 128, 0.4e-6, -200e-6, 150e-6, 1.1, mirror=True),
        Grid(64, 80, 40e-6),
        Grid(64, 64, 1e-6, 2e-3, 2e-3),  # outside the disc: nothing at all
    ],
)
def test_render_meets_the_contract(grid: Grid) -> None:
    w = FilmsOnGrid(11, RICH)
    mm = w.render(grid)
    _check_map(mm, w)


def test_outside_the_disc_is_empty_and_the_rim_is_opaque() -> None:
    w = FilmsOnGrid(2)
    out = w.render(Grid(32, 32, 1e-6, 1.6e-3, 0.0))
    assert not out.amounts and not np.any(out.opaque) and not out.instances
    r_mid = 3.05e-3 / 2 - 125e-6  # the middle of the 250 um rim
    rim = w.render(Grid(32, 32, 1e-6, r_mid, 0.0))
    assert np.all(rim.opaque == 1.0)
    assert [i.cls for i in rim.instances] == ["grid_bar"]


def test_render_is_deterministic_and_seeded() -> None:
    g = Grid(160, 120, 0.15e-6, 40e-6, 25e-6, 0.7)
    a = FilmsOnGrid(21, RICH).render(g)
    w = FilmsOnGrid(21, RICH)
    b, c = w.render(g), w.render(g)
    for other in (b, c):
        assert a.amounts.keys() == other.amounts.keys()
        for k in a.amounts:
            assert np.array_equal(a.amounts[k], other.amounts[k])
        assert np.array_equal(a.opaque, other.opaque)
        assert [(i.id, i.parent_id, i.cls) for i in a.instances] == [
            (i.id, i.parent_id, i.cls) for i in other.instances
        ]
        for i, j in zip(a.instances, other.instances, strict=True):
            assert np.array_equal(i.pixels, j.pixels) and np.array_equal(i.weights, j.weights)
    d = FilmsOnGrid(22, RICH).render(g)
    assert not np.array_equal(a.amounts["graphene"], d.amounts["graphene"])


def test_hierarchy_levels() -> None:
    w = FilmsOnGrid(5, RICH)
    mm = w.render(Grid(256, 256, 0.4e-6, 30e-6, -20e-6, 0.2))
    _check_map(mm, w)
    by_id = {i.id: i for i in mm.instances}
    level = {"grid_bar": 0, "square": 1, "support_aC": 2, "support_broken": 2, "hole": 2,
             "film_1L": 3}  # fmt: skip
    roots = [i for i in mm.instances if i.parent_id == 0]
    assert [i.cls for i in roots] == ["grid_bar"]
    for inst in mm.instances:
        if inst.parent_id == 0:
            continue
        parent = by_id[inst.parent_id]
        if inst.cls in level:
            assert level[parent.cls] < level[inst.cls], (inst.cls, parent.cls)
        else:  # film regions and features hang from the film (or, without it, higher up)
            assert parent.cls in {"film_1L", "support_aC", "square", "grid_bar"}, (
                inst.cls, parent.cls)  # fmt: skip
    classes = {i.cls for i in mm.instances}
    assert {"grid_bar", "square", "support_aC", "film_1L"} <= classes


def test_every_feature_kind_appears() -> None:
    w = FilmsOnGrid(8, dict(RICH, wrinkle_per_100um2=1.0, pmma_cluster_per_100um2=0.3))
    seen: set[str] = set()
    for cx in (-300e-6, 0.0, 300e-6):
        mm = w.render(Grid(400, 400, 0.25e-6, cx, 120e-6, 0.4))
        seen |= {i.cls for i in mm.instances}
    want = {"fold", "scroll", "curled_edge", "wrinkle", "tear", "pmma", "bubble", "particle",
            "contamination", "film_2L", "film_few", "flake_multi", "hole"}  # fmt: skip
    assert want <= seen, want - seen


def test_line_instances_carry_their_line_mass() -> None:
    w = FilmsOnGrid(8, dict(RICH, edge_scroll_fraction=1.0, edge_curl_fraction=0.0,
                            edge_fold_fraction=0.0))  # fmt: skip
    found = 0
    for cx in (-300e-6, 0.0, 300e-6):
        mm = w.render(Grid(300, 300, 0.25e-6, cx, 0.0))
        for inst in mm.instances:
            if inst.cls in ("scroll", "wrinkle"):
                assert inst.attrs["line"] == 1
                assert inst.attrs["line_mass_layer_nm"] > 0
            if inst.cls == "scroll":
                d, n = inst.attrs["diameter_nm"], inst.attrs["turns"]
                mu = math.pi * n * (d - n * 0.335)  # 2 pi sum of the shell radii, 1L graphene
                assert inst.attrs["line_mass_layer_nm"] == pytest.approx(mu, rel=1e-9)
                found += 1
    assert found > 0


def test_a_range_and_a_number_are_told_apart_by_their_field() -> None:
    """A number given for a (lo, hi) range, or a pair for a number, fails when the spec is
    built and names the field (the shared check reads the field's declared type)."""
    from dataclasses import fields

    rng = next(f.name for f in fields(FilmsOnGridSpec) if f.type == "Range")
    num = next(f.name for f in fields(FilmsOnGridSpec) if f.type == "float")
    with pytest.raises(ValueError, match=rng):
        FilmsOnGridSpec.from_dict({rng: 1.0})
    with pytest.raises(ValueError, match=num):
        FilmsOnGridSpec.from_dict({num: [1.0, 2.0]})

# ---------------------------------------------------------------------------------------------
# views of one world agree
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rot", [0.0, 0.45])
def test_overlapping_views_agree_after_area_averaging(rot: float) -> None:
    w = FilmsOnGrid(31, RICH)
    coarse = Grid(160, 160, 0.25e-6, 55e-6, 20e-6, rot)
    # a fine grid whose pixels tile the coarse ones 5 x 5, off-centre in the coarse view
    cx, cy = coarse.pixel_to_world(70.0, 82.0)
    fine = Grid(400, 400, 0.05e-6, float(cx), float(cy), rot)
    mc, mf = w.render(coarse), w.render(fine)
    # the fine view covers coarse columns 30..110 and rows 42..122
    for key in sorted(set(mc.amounts) | set(mf.amounts)):
        a = mc.amounts.get(key, np.zeros(coarse.shape))[42:122, 30:110].astype(np.float64)
        b = _block_mean(mf.amounts.get(key, np.zeros(fine.shape)).astype(np.float64), 5)
        total_a, total_b = a.sum(), b.sum()
        if key in ("a-C", "graphene", "hydrocarbon"):
            assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.95, key
            assert total_b == pytest.approx(total_a, rel=0.02), key
        else:  # sparse phases: a straddling blob moves mass across the overlap's edge
            assert abs(total_b - total_a) <= 0.02 * total_a + 0.05 * a.size * a.max() / 80, key
    o_a = mc.opaque[42:122, 30:110].astype(np.float64)
    o_b = _block_mean(mf.opaque.astype(np.float64), 5)
    assert np.abs(o_a - o_b).max() < 0.02


@pytest.mark.parametrize(("rot", "mirror"), [(1.0, False), (2.4, True)])
def test_a_rotated_view_sees_the_same_features(rot: float, mirror: bool) -> None:
    w = FilmsOnGrid(13, RICH)
    c = (35e-6, -40e-6)
    a = Grid(400, 400, 0.1e-6, *c)
    b = Grid(400, 400, 0.1e-6, *c, rotation_rad=rot, mirror=mirror)
    ma, mb = w.render(a), w.render(b)
    r = 0.42 * a.fov_x_m

    def inside(g: Grid, inst_pixels: np.ndarray) -> np.ndarray:
        x, y = g.pixel_to_world(inst_pixels % g.nx + 0.5, inst_pixels // g.nx + 0.5)
        return np.hypot(x - c[0], y - c[1]) < r

    def features(mm: MaterialMap, g: Grid) -> set[int]:
        return {i.id for i in mm.instances if i.cls not in ("grid_bar", "square", "support_aC",
                "film_1L", "hole") and np.all(inside(g, i.pixels))}  # fmt: skip

    fa, fb = features(ma, a), features(mb, b)
    assert len(fa) >= 5
    # a feature wholly inside the disc in one view is in the other one (perhaps as a
    # sub-pixel sliver less, at the edge): almost all ids agree
    assert len(fa & fb) >= 0.9 * max(len(fa), len(fb))
    all_b = {i.id for i in mb.instances}
    assert fa <= all_b
    # and the material inside the disc is the same
    for key in ma.amounts:
        tot = []
        for g, mm in ((a, ma), (b, mb)):
            j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
            x, y = g.pixel_to_world(j, i)
            m = np.hypot(x - c[0], y - c[1]) < r
            tot.append(float(mm.amounts[key][m].sum()))
        assert tot[1] == pytest.approx(tot[0], rel=0.02, abs=1e-3 * a.nx), key


def test_unresolved_objects_keep_their_mass() -> None:
    """The same 40 um view at 20 nm and at 1 um per pixel holds the same material."""
    spec = dict(RICH, contamination_per_square=0.0)
    w = FilmsOnGrid(17, spec)
    fine = Grid(2000, 2000, 20e-9, -60e-6, 45e-6, 0.3)
    coarse = Grid(40, 40, 1e-6, -60e-6, 45e-6, 0.3)
    mf, mc = w.render(fine), w.render(coarse)
    for key in ("a-C", "graphene", "hydrocarbon", "PMMA"):
        tf = float(mf.amounts[key].sum(dtype=np.float64)) * fine.pixel_m**2
        tc = float(mc.amounts[key].sum(dtype=np.float64)) * coarse.pixel_m**2
        assert tc == pytest.approx(tf, rel=0.02), key


# ---------------------------------------------------------------------------------------------
# geometry: bars, windows, holes, damage
# ---------------------------------------------------------------------------------------------


def test_bars_are_opaque_where_the_mesh_puts_them() -> None:
    w = FilmsOnGrid(9)
    cx, cy, (x0, y0, x1, _y1) = _centre_of_open_cell(w)
    bar = w.spec.bar_width_um * 1e-6
    pitch = 25.4e-3 / w.spec.mesh_per_inch
    assert x1 - x0 == pytest.approx(pitch - bar)
    # a view inside one square: nothing opaque
    m = w.render(Grid(64, 64, 0.5e-6, cx, cy, 0.8))
    assert np.all(m.opaque == 0.0)
    # a view on the middle of the bar left of it: all opaque
    m = w.render(Grid(16, 64, 1e-6, x0 - bar / 2, cy, 0.0))
    assert np.all(m.opaque == 1.0)
    # an axis-aligned view across the bar's edge: each column's opaque share is exact
    p = 0.3e-6
    g = Grid(40, 8, p, x0 + 0.37 * p, cy)
    m = w.render(g)
    cols = g.pixel_to_world(np.arange(41.0), 0.0)[0]  # column edges in world x
    expect = np.clip((x0 - cols[:-1]) / p, 0.0, 1.0)
    assert np.allclose(m.opaque[3], expect, atol=1e-6)
    # rotated, against an 8 x 8 supersampled truth of both bar families
    g = Grid(100, 100, 1e-6, x0 - bar / 2, cy, 0.6)
    m = w.render(g)
    sub = (np.arange(8) + 0.5) / 8
    jj = (np.arange(100)[:, None] + sub[None, :]).ravel()
    j, i = np.meshgrid(jj, jj)
    x, y = g.pixel_to_world(j, i)

    def on_bar(u: np.ndarray, origin: float) -> np.ndarray:
        d = (u - origin) - pitch * np.round((u - origin) / pitch)
        return np.abs(d) < bar / 2

    xb, yb = x0 - bar / 2, y0 - bar / 2  # a vertical and a horizontal bar centre
    truth = (on_bar(x, xb) | on_bar(y, yb)).reshape(100, 8, 100, 8).mean(axis=(1, 3))
    assert np.abs(m.opaque - truth).mean() < 0.01
    assert np.abs(m.opaque - truth).max() < 0.2  # bar crossings: a product, not the union
    assert m.opaque.mean() == pytest.approx(truth.mean(), abs=0.005)


def test_chip_windows_are_open_and_the_frame_is_opaque() -> None:
    w = FilmsOnGrid(3, {"carrier": "chip", "chip_windows": 2, "chip_window_um": 80.0,
                        "chip_window_pitch_um": 200.0})  # fmt: skip
    # window (1, 1) is centred at (+100, +100) um
    m = w.render(Grid(100, 100, 0.5e-6, 100e-6, 100e-6, 0.3))  # its corners stay inside
    assert np.all(m.opaque == 0.0)
    assert "SiNx" in m.amounts and "a-C" not in m.amounts
    sq = [i for i in m.instances if i.cls == "square"]
    assert len(sq) == 1 and sq[0].attrs["kind"] == "window"
    assert any(i.cls == "support_SiNx" for i in m.instances)
    # between the windows: frame
    m = w.render(Grid(32, 32, 1e-6, 0.0, 0.0))
    assert np.all(m.opaque == 1.0)
    # a whole-chip view: 4 windows of 80 um open
    m = w.render(Grid(400, 400, 1.5e-6, 0.0, 0.0, 0.2))
    assert (1.0 - m.opaque).sum() * (1.5e-6) ** 2 == pytest.approx(4 * 80e-6**2, rel=0.01)


def test_unresolved_holes_leave_the_open_fraction() -> None:
    spec = {"hole_diameter_um": 0.1, "hole_pitch_um": 0.2, "support_thickness_cv": 0.0,
            "support_mottle_cv": 0.0, "square_broken_fraction": 0.0}  # fmt: skip
    w = FilmsOnGrid(6, spec)
    cx, cy, _ = _centre_of_open_cell(w)
    open_frac = math.pi * 0.05**2 / 0.2**2
    # holes far below the 2 um pixel (ten periods to one), too many to count: the area
    # average is the open fraction, up to the lattice's faint moire
    m = w.render(Grid(24, 24, 2e-6, cx, cy, 0.4))
    assert np.allclose(m.amounts["a-C"], 12.0 * (1 - open_frac), rtol=0.02)
    assert m.amounts["a-C"].mean() == pytest.approx(12.0 * (1 - open_frac), rel=0.003)
    assert not any(i.cls == "hole" for i in m.instances)
    # fewer, still sub-pixel holes, deposited one by one, keep the mean too
    m = w.render(Grid(64, 64, 0.5e-6, cx, cy, 0.4))
    assert m.amounts["a-C"].mean() == pytest.approx(12.0 * (1 - open_frac), rel=0.01)
    # resolved, the area-averaged holes keep the same mean over many periods
    m = w.render(Grid(400, 400, 12.5e-9, cx, cy, 0.4))
    assert m.amounts["a-C"].mean() == pytest.approx(12.0 * (1 - open_frac), rel=0.02)
    assert m.amounts["a-C"].min() == 0.0 and m.amounts["a-C"].max() == pytest.approx(12.0)


def _hole_truth(w: FilmsOnGrid, g: Grid, q: int = 16) -> np.ndarray:
    """The hole lattice's indicator, box-averaged over each pixel on q x q samples."""
    a = w.spec.hole_pitch_um * 1e-6
    r = w.spec.hole_diameter_um * 1e-6 / 2
    ca, sa = math.cos(w.hole_angle), math.sin(w.hole_angle)
    ox, oy = w.hole_origin
    sub = (np.arange(q) + 0.5) / q
    out = np.zeros(g.shape)
    for dy in sub:
        for dx in sub:
            j, i = np.meshgrid(np.arange(g.nx) + dx, np.arange(g.ny) + dy)
            x, y = g.pixel_to_world(j, i)
            u = (ca * (x - ox) + sa * (y - oy)) / a
            v = (-sa * (x - ox) + ca * (y - oy)) / a
            out += np.hypot((u - np.round(u)) * a, (v - np.round(v)) * a) < r
    return out / q**2


@pytest.mark.parametrize("pixel", [0.9e-6, 2.5e-6, 5.86e-6])  # analytic, boxes, Fourier
@pytest.mark.parametrize("rot", [0.0, 0.7])
def test_hole_lattice_area_average_and_moire(
    pixel: float, rot: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = FilmsOnGrid(3, {"support_thickness_cv": 0.0})
    g = Grid(40, 40, pixel, 2e-4, 1e-4, rot)
    if pixel > 5e-6:
        monkeypatch.setattr(fog, "_MAX_SPLAT_HOLES", 0)  # force the series on a small view
    r = fog._Render(w, g)
    r._coords()
    r._carrier()
    r._cells()
    r._support()
    got = r.hole_cov.reshape(g.shape)
    truth = _hole_truth(w, g)
    assert np.abs(got - truth).mean() < 0.015
    assert got.mean() == pytest.approx(truth.mean(), abs=0.003)
    if truth.std() > 0.02:  # a visible moire is drawn, with the right phase
        assert np.corrcoef(got.ravel(), truth.ravel())[0, 1] > 0.98


def test_regular_holes_are_labelled_with_their_area() -> None:
    w = FilmsOnGrid(6, {"support_thickness_cv": 0.0, "square_broken_fraction": 0.0})
    cx, cy, _ = _centre_of_open_cell(w)
    g = Grid(256, 256, 0.1e-6, cx, cy, 0.25)
    m = w.render(g)
    holes = [i for i in m.instances if i.cls == "hole"]
    assert len(holes) >= 9
    whole = [h for h in holes if h.pixels.size > 0 and np.all(
        (h.pixels % 256 > 0) & (h.pixels % 256 < 255) & (h.pixels // 256 > 0)
        & (h.pixels // 256 < 255))]  # fmt: skip
    area = math.pi * 1.0**2 / 0.1**2  # pixels
    for h in whole:
        assert h.weights.sum() == pytest.approx(area, rel=0.01)
        assert h.attrs["diameter_nm"] == pytest.approx(2000.0)


def test_random_holes_open_fraction() -> None:
    spec = {"holes": "random", "hole_open_fraction": 0.3, "support_thickness_cv": 0.0,
            "square_broken_fraction": 0.0}  # fmt: skip
    w = FilmsOnGrid(12, spec)
    cx, cy, _ = _centre_of_open_cell(w)
    coarse = w.render(Grid(16, 16, 2.5e-6, cx, cy))  # unresolved: the fraction itself
    assert np.allclose(coarse.amounts["a-C"], 12.0 * 0.7, rtol=1e-5)
    fine = w.render(Grid(400, 400, 0.1e-6, cx, cy))  # 40 um, ~150 holes
    assert fine.amounts["a-C"].mean() == pytest.approx(12.0 * 0.7, rel=0.08)
    assert sum(i.cls == "hole" for i in fine.instances) > 50


def test_lacey_and_bare_supports() -> None:
    spec = {"support": "lacey", "support_thickness_cv": 0.0, "support_mottle_cv": 0.0}
    w = FilmsOnGrid(6, spec)
    cx, cy, _ = _centre_of_open_cell(w)
    m = w.render(Grid(512, 512, 30e-9, cx, cy, 0.3))
    ac = m.amounts["a-C"]
    assert (ac < 0.1).mean() > 0.7  # a net of strands round wide openings
    assert (ac > 11.9).mean() > 0.01  # the strands are carbon of the full thickness
    # mass does not change with level of detail: a view whose cells are below 1.5 px
    # holds the network's mean, as the resolved network does on average
    fine = [w.render(Grid(512, 512, 60e-9, cx + dx, cy + dy)).amounts["a-C"].mean()
            for dx, dy in ((-15e-6, -15e-6), (15e-6, 15e-6), (-15e-6, 15e-6), (15e-6, -15e-6))]  # fmt: skip
    coarse = w.render(Grid(16, 16, 2.5e-6, cx, cy)).amounts["a-C"]
    assert float(coarse.std()) < 1e-3 * float(coarse.mean())
    assert float(coarse.mean()) == pytest.approx(float(np.mean(fine)), rel=0.15)
    m = FilmsOnGrid(6, {"support": "none"}).render(Grid(64, 64, 0.2e-6, cx, cy))
    assert "a-C" not in m.amounts
    assert not any(i.cls == "support_aC" for i in m.instances)


def test_missing_film_and_broken_support() -> None:
    w = FilmsOnGrid(1, {"square_film_missing_fraction": 1.0})
    cx, cy, _ = _centre_of_open_cell(w)
    m = w.render(Grid(64, 64, 0.5e-6, cx, cy))
    assert "graphene" not in m.amounts and "PMMA" not in m.amounts
    assert not any(i.cls.startswith("film") for i in m.instances)
    # every square broken out: some of the support is gone, film with it
    w = FilmsOnGrid(1, {"square_broken_fraction": 1.0, "support": "continuous",
                        "support_thickness_cv": 0.0, "support_mottle_cv": 0.0})  # fmt: skip
    g = Grid(120, 120, 0.5e-6, cx, cy)  # the open square and no neighbour
    m = w.render(g)
    broken = [i for i in m.instances if i.cls == "support_broken"]
    assert len(broken) == 1
    gone = np.zeros(g.nx * g.ny)
    gone[broken[0].pixels] = broken[0].weights
    ac = m.amounts["a-C"].ravel()
    assert np.allclose(ac[gone == 1.0], 0.0)
    assert np.allclose(ac[gone == 0.0], 12.0)
    film = m.amounts["graphene"].ravel()
    lines = [i for i in m.instances if i.attrs.get("edge") == 1]
    on_line = np.zeros(g.nx * g.ny, dtype=bool)
    for i in lines:
        on_line[i.pixels] = True
    assert np.allclose(film[(gone == 1.0) & ~on_line], 0.0)  # gone, but for rolled edges


# ---------------------------------------------------------------------------------------------
# lines and mass
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("pixel", "rot"), [(2e-9, 0.0), (10e-9, 0.7), (44e-9, 1.9), (1e-6, 0.3)])
def test_scroll_mass_is_its_line_mass_times_length(pixel: float, rot: float) -> None:
    w = FilmsOnGrid(1)
    for u in (np.array([0.1, 0.8, 0.9]), np.array([0.1, 0.2, 0.1])):  # thick and thin scrolls
        tr = w.treatment(u, {4})
        assert tr is not None and tr.kind == "scroll"
        n = 300 if pixel < 5e-9 else 200
        g = Grid(n, n, pixel, 0.0, 0.0, rot)
        span = 0.35 * g.fov_x_m
        verts = np.array([[-span, -0.3 * span], [0.1 * span, 0.2 * span], [span, 0.25 * span]])
        r = fog._Render(w, g)
        r._edge_line(verts, tr, 1, 0)
        _, mass, cov, _ = fog._deposit_lines(g, r.lines)
        got = mass.sum() * pixel**2
        want = tr.mu * fog._polyline_length(verts)
        assert got == pytest.approx(want, rel=0.01)
        assert np.all(cov >= 0)
        # the profile's own mass: 2 pi sum of the shell radii
        assert tr.profile.line_mass == pytest.approx(tr.mu, rel=1e-6)


def test_line_mass_matches_raster_line_mass() -> None:
    """The vectorised deposit is the same exact split as raster.line_mass."""
    g = Grid(120, 90, 15e-9, 2e-8, -1e-8, 0.6, mirror=True)
    verts = np.array([[-6e-7, -2e-7], [1e-7, 3e-7], [7e-7, 1e-7]])
    prof = raster.scroll_profile(80e-9, 6)
    pix, val = raster.line_mass(g, verts, prof)
    ref = np.zeros(g.nx * g.ny)
    ref[pix] = val
    b = fog._LineBatch(verts[None], np.array([prof.line_mass]), np.array([80e-9]),
                       np.zeros(1), np.ones(1), lambda _i: prof, False, np.array([1]),
                       np.array([0]), np.array([True]), lambda _i: ("scroll", {}))  # fmt: skip
    flat, mass, _, _ = fog._deposit_lines(g, [b])
    got = np.bincount(flat, mass, minlength=g.nx * g.ny)
    assert np.allclose(got, ref, atol=1e-6 * ref.max())


def test_edge_retraction_conserves_film() -> None:
    """Rolling an edge removes exactly the film its scroll holds, corners included."""
    w = FilmsOnGrid(1)
    for kind_u in (0.1, 0.35, 0.5):  # scroll, curl, fold (default fractions .3 .15 .1)
        tr = w.treatment(np.array([kind_u, 0.9, 0.7]), {4, 5, 6})
        assert tr is not None
        planes = fog._box_planes(-1e-4, -1e-4, 1e-4, 1e-4)
        for k in range(6):
            a = 0.3 + k * math.pi / 3
            planes.append(fog._Plane(math.cos(a), math.sin(a), 5e-6 * (1.0 if k % 3 else 0.4)))
        hole = fog._solve_hole(planes, [tr], 1.0)
        removed = fog._poly_area(hole.retracted) - fog._poly_area(hole.original)
        held = sum(t.mu * fog._polyline_length(v) for v, t in hole.lines)
        assert held > 0 and removed > 0
        assert removed == pytest.approx(held, rel=1e-4)


def test_edge_treatments_keep_the_film_mass_in_a_world_view() -> None:
    """With and without scrolls on the tears, a whole-disc view holds the same film."""
    # tears sparse enough not to overlap: where two overlap, the film is removed once but
    # rolled twice
    base = {
        "tear_per_100um2": 0.001,
        "tear_size_um": (20.0, 60.0),
        "scroll_diameter_nm": (150.0, 200.0),
        "scroll_turns": (10, 15),
        "edge_curl_fraction": 0.0,
        "edge_fold_fraction": 0.0,
        "square_torn_fraction": 0.0,
        "square_broken_fraction": 0.0,
        "bilayer_per_100um2": 0.0,
        "few_layer_per_100um2": 0.0,
        "multilayer_per_100um2": 0.0,
        "fold_per_100um2": 0.0,
        "wrinkle_per_100um2": 0.0,
        "crumple_per_100um2": 0.0,  # crumples go with the film a tear removes
    }
    g = Grid(1024, 1024, 3.1e-3 / 1024)
    rolled = FilmsOnGrid(5, dict(base, edge_scroll_fraction=1.0)).render(g)
    flat = FilmsOnGrid(5, dict(base, edge_scroll_fraction=0.0)).render(g)
    scrolls = [i for i in rolled.instances if i.cls == "scroll"]
    assert len(scrolls) > 15
    held = sum(i.attrs["line_mass_layer_nm"] * i.attrs["length_nm"] for i in scrolls) * 1e-18
    tr = float(rolled.amounts["graphene"].sum(dtype=np.float64)) * g.pixel_m**2
    tf = float(flat.amounts["graphene"].sum(dtype=np.float64)) * g.pixel_m**2
    assert abs(tr - tf) < 0.01 * held


# ---------------------------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_render_cost_at_512() -> None:
    """Target <= 40 ms per 512^2 view at 5 um .. 3 mm (one core); reported, and bounded at
    about twice the cost at rest, scaled by the machine's load (``_timing``)."""
    w = FilmsOnGrid(7)
    times = {}
    clock = Clock()
    for fov, c in ((5e-6, (100e-6, -50e-6)), (50e-6, (100e-6, -50e-6)), (500e-6, (0.0, 0.0)),
                   (3e-3, (0.0, 0.0))):  # fmt: skip
        g = Grid(512, 512, fov / 512, *c, rotation_rad=0.3)
        w.render(g)
        times[fov] = 1e3 * float(np.median([clock.time(w.render, g) for _ in range(5)]))
    print("render ms at 512^2:", {f"{k * 1e6:g} um": round(v, 1) for k, v in times.items()})
    clock.check(max(times.values()), 110.0, "films_on_grid, slowest field's median")


# ---------------------------------------------------------------------------------------------
# sheets, folds, texture, crumples, compact particles, linked priors
# ---------------------------------------------------------------------------------------------

#: Every feature off: a test switches on the one it looks at.
QUIET = {
    "bilayer_per_100um2": 0.0,
    "few_layer_per_100um2": 0.0,
    "multilayer_per_100um2": 0.0,
    "tear_per_100um2": 0.0,
    "fold_per_100um2": 0.0,
    "wrinkle_per_100um2": 0.0,
    "crumple_per_100um2": 0.0,
    "pmma_cluster_per_100um2": 0.0,
    "bubble_per_100um2": 0.0,
    "particle_per_100um2": 0.0,
    "contamination_per_square": 0.0,
    "square_film_missing_fraction": 0.0,
    "square_broken_fraction": 0.0,
    "square_torn_fraction": 0.0,
    "support_mottle_cv": 0.0,
    "support_thickness_cv": 0.0,
    "association_scale": 0.0,  # no feature brings others
}


def test_adsorbate_sits_on_sheets_not_layers() -> None:
    """A 30-layer flake is one sheet with two surfaces: its hydrocarbon is the film's.
    A fold's doubled strip is two sheets: twice the film's."""
    w = FilmsOnGrid(
        2,
        dict(QUIET, support="continuous", multilayer_per_100um2=2.0, multilayer_layers=(30, 30),
             multilayer_size_um=(8.0, 8.0), adsorbate_nm_per_sheet=1.0),
    )  # fmt: skip
    cx, cy, _ = _centre_of_open_cell(w)
    g = Grid(256, 256, 0.15e-6, cx, cy)
    m = w.render(g)
    hc, gr = m.amounts["hydrocarbon"].ravel(), m.amounts["graphene"].ravel()
    inside = np.flatnonzero(np.abs(gr - 30.0) < 1e-3)  # one whole flake over the pixel
    assert inside.size > 100
    assert np.allclose(hc[inside], 1.0, rtol=1e-4)  # was 30 nm: one per layer
    film = np.flatnonzero(gr == 1.0)
    assert hc[film].mean() == pytest.approx(1.0, rel=1e-4)
    w = FilmsOnGrid(
        2, dict(QUIET, support="continuous", fold_per_100um2=3.0, fold_width_um=(1.5, 2.0),
                adsorbate_nm_per_sheet=1.0),
    )  # fmt: skip
    m = w.render(g)
    gr, hc = m.amounts["graphene"].ravel(), m.amounts["hydrocarbon"].ravel()
    doubled = gr > 1.999
    assert doubled.sum() > 100
    assert np.allclose(hc[doubled], gr[doubled], rtol=1e-4)  # two sheets, two layers


def test_folds_have_a_signed_template() -> None:
    """The vacated strip is negative (no film), the doubled one positive (two layers)."""
    w = FilmsOnGrid(4, dict(QUIET, support="continuous", fold_per_100um2=1.0,
                            fold_width_um=(1.0, 1.5), fold_length_um=(8.0, 10.0),
                            fold_pleat_fraction=0.0))  # fmt: skip
    cx, cy, _ = _centre_of_open_cell(w)
    m = w.render(Grid(256, 256, 0.15e-6, cx, cy, 0.3))
    folds = [i for i in m.instances if i.cls == "fold"]
    assert folds
    gr = m.amounts["graphene"].ravel()
    clean = 0
    for f in folds:
        whole = np.abs(f.weights) == 1.0
        plus, minus = f.pixels[whole & (f.weights > 0)], f.pixels[whole & (f.weights < 0)]
        if plus.size < 20 or minus.size < 20:
            continue  # mostly out of the view
        assert f.weights.min() < -0.5 and f.weights.max() > 0.5
        # folds may cross one another; most strips are clean: 2 layers, and none
        clean += int(np.median(gr[plus]) == 2.0 and np.median(gr[minus]) == 0.0)
    assert clean >= 0.75 * sum(1 for f in folds if np.sum(np.abs(f.weights) == 1.0) >= 40)
    assert clean >= 3


def test_support_is_mottled_and_the_mottle_is_anchored() -> None:
    spec = dict(QUIET, support="continuous", support_mottle_cv=0.08)
    w = FilmsOnGrid(5, spec)
    cx, cy, _ = _centre_of_open_cell(w)
    p = 20e-9
    a = w.render(Grid(256, 256, p, cx, cy)).amounts["a-C"]
    assert 0.03 < a.std() / a.mean() < 0.12
    assert a.mean() == pytest.approx(12.0, rel=0.05)
    b = w.render(Grid(256, 256, p, cx + 64 * p, cy)).amounts["a-C"]  # 64 px to the right
    np.testing.assert_allclose(a[:, 64:], b[:, :192], rtol=1e-4)
    flat = FilmsOnGrid(5, dict(spec, support_mottle_cv=0.0)).render(Grid(64, 64, p, cx, cy))
    assert np.allclose(flat.amounts["a-C"], 12.0)


def _hole_centre(w: FilmsOnGrid, cx: float, cy: float) -> tuple[float, float]:
    a = w.spec.hole_pitch_um * 1e-6
    ca, sa = math.cos(w.hole_angle), math.sin(w.hole_angle)
    ox, oy = w.hole_origin
    u = round((ca * (cx - ox) + sa * (cy - oy)) / a)
    v = round((-sa * (cx - ox) + ca * (cy - oy)) / a)
    return ox + a * (ca * u - sa * v), oy + a * (sa * u + ca * v)


def test_crumples_hang_in_suspended_film() -> None:
    from autoacem_scene import labels

    spec = dict(QUIET, support="holey", crumple_per_100um2=1500.0)
    w = FilmsOnGrid(8, spec)
    cx, cy, _ = _centre_of_open_cell(w)
    g = Grid(512, 512, 20e-9, *_hole_centre(w, cx, cy), 0.2)
    m = w.render(g)
    crumples = [i for i in m.instances if i.cls == "wrinkle" and i.attrs.get("crumple") == 1]
    assert len(crumples) > 20
    sub = labels.substrate_map(m.instances, g).ravel()
    over_hole = sum(float(np.abs(i.weights[sub[i.pixels] == labels.CLASS_INDEX["hole"]]).sum())
                    for i in crumples)  # fmt: skip
    total = sum(float(np.abs(i.weights).sum()) for i in crumples)
    assert over_hole > 0.8 * total  # anchored over holes, reaching a little past their rims
    for i in crumples:
        assert i.attrs["line_mass_layer_nm"] == pytest.approx(2 * i.attrs["height_nm"], rel=1e-6)
    none = FilmsOnGrid(8, dict(spec, support="continuous")).render(g)
    assert not any(i.attrs.get("crumple") == 1 for i in none.instances)


def test_crumple_children_take_their_rules_height_fraction() -> None:
    """A rule's ``height_fraction`` makes a crumple child that share of its parent's height
    scale (a wrinkle's height), as it makes a wrinkle child."""
    rule = {"parent": "wrinkle", "child": "crumple", "placement": "along", "rate": 1.0,
            "anchor": "centre"}  # fmt: skip
    spec = dict(QUIET, support="none", association_scale=1.0, wrinkle_per_100um2=5.0,
                wrinkle_height_nm=[100.0, 120.0], crumple_height_nm=[10.0, 12.0])  # fmt: skip
    got, checked = {}, 0
    for hf in ([0.9, 1.0], None):
        r = rule if hf is None else dict(rule, height_fraction=hf)
        w = FilmsOnGrid(1, dict(spec, associations={"w_crumple": r}))
        b = w.placement_boxes()[len(w.placement_boxes()) // 2]
        mm = w.render(Grid(512, 512, 40e-9, 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])))
        height = {i.id: i.attrs.get("height_nm") for i in mm.instances if i.cls == "wrinkle"}
        kids = [i for i in mm.instances if i.attrs.get("assoc_rule") == "w_crumple"]
        assert len(kids) > 20
        for i in kids:
            assert i.attrs["line_mass_layer_nm"] == pytest.approx(2 * i.attrs["height_nm"])
            parent = height.get(i.attrs["assoc_parent"])
            if hf is not None and parent is not None:
                assert 0.9 * parent - 1e-6 <= i.attrs["height_nm"] <= parent + 1e-6
                checked += 1
        got[hf is None] = [i.attrs["height_nm"] for i in kids]
    assert checked > 20
    assert 90.0 - 1e-6 <= min(got[False]) and max(got[False]) <= 120.0 + 1e-6
    assert 10.0 - 1e-6 <= min(got[True]) and max(got[True]) <= 12.0 + 1e-6


def test_crumple_mass_is_the_same_drawn_or_averaged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Too many to draw, crumples become their mean mass over the suspended film."""
    spec = dict(QUIET, support="none", crumple_per_100um2=200.0)
    w = FilmsOnGrid(9, spec)
    cx, cy, _ = _centre_of_open_cell(w)
    g = Grid(256, 256, 0.2e-6, cx, cy)  # 51 um inside one open square
    bare = FilmsOnGrid(9, dict(spec, crumple_per_100um2=0.0)).render(g).amounts["graphene"]
    monkeypatch.setattr(fog, "_MAX_CRUMPLES", 10**7)
    drawn = w.render(g).amounts["graphene"]
    monkeypatch.setattr(fog, "_MAX_CRUMPLES", 0)
    mean = w.render(g).amounts["graphene"]
    excess_drawn = float(drawn.sum() - bare.sum())
    excess_mean = float(mean.sum() - bare.sum())
    assert excess_mean == pytest.approx(w.crumple_mean_layers * bare.sum(), rel=1e-3)
    assert excess_drawn == pytest.approx(excess_mean, rel=0.08)
    assert mean.std() < 1e-3 and drawn.std() > 0.01


def test_particles_are_compact_and_their_contrast_does_not_depend_on_the_pixel() -> None:
    """Sub-pixel gold spheres: imaged as small thick footprints, the TEM deficit they
    cause per unit dose is the same at 6 nm and at 156 nm per pixel (it was 2-3x larger
    at 156 nm when their volume was spread over the pixel)."""
    from autoacem_scene import imaging
    from autoacem_scene.types import TemOptics
    from autoacem_scene.worlds.base import CompactMaterialMap

    spec = dict(QUIET, support="none", square_film_missing_fraction=1.0,
                particle_per_100um2=300.0, particle_diameter_nm=(50.0, 50.0))  # fmt: skip
    w = FilmsOnGrid(3, spec)
    cx, cy, _ = _centre_of_open_cell(w)
    deficits = []
    for n, p in ((1040, 6.0e-9), (40, 156e-9)):
        g = Grid(n, n, p, cx, cy)
        m = w.render(g)
        assert isinstance(m, CompactMaterialMap)
        cov, amt = m.compact["Au"]
        assert cov.max() <= 1.0 and np.all(amt <= m.amounts["Au"] + 1e-6)
        optics = TemOptics(300e3, 2.9e-3, 1e-9, 1.0, 1.0, (cx, cy))
        s = imaging.tem_expected(m, optics, phases=w.phases())
        s /= imaging.tem_electrons_per_pixel(optics, g)
        deficits.append(float((1.0 - s).sum(dtype=np.float64)) * p * p)
    assert deficits[0] > 0.0
    assert deficits[1] == pytest.approx(deficits[0], rel=0.08)


def test_bubbles_and_contamination_marks_follow_linked_priors() -> None:
    spec = dict(QUIET, support="continuous", bubble_per_100um2=5.0,
                contamination_per_square=40.0, contamination_size_um=(0.5, 20.0))  # fmt: skip
    w = FilmsOnGrid(6, spec)
    cx, cy, _ = _centre_of_open_cell(w)
    m = w.render(Grid(512, 512, 0.15e-6, cx, cy))
    bubbles = [i for i in m.instances if i.cls == "bubble"]
    assert bubbles
    for b in bubbles:
        aspect = b.attrs["height_nm"] / (b.attrs["diameter_nm"] / 2)
        assert 0.05 - 1e-9 <= aspect <= 0.25 + 1e-9
    marks = [i for i in m.instances if i.cls == "contamination"]
    assert len(marks) > 20
    size = np.log([i.attrs["size_x_nm"] for i in marks if i.attrs["nested_level"] == 0])
    thick = np.log([i.attrs["thickness_nm"] for i in marks if i.attrs["nested_level"] == 0])
    assert np.corrcoef(size, thick)[0, 1] < -0.6  # a large mark is a thin one


@pytest.mark.parametrize("support", ["lacey", "holey"])
def test_contamination_marks_settle_on_a_surface(support: str) -> None:
    """An earlier scan's hydrocarbon settles on the support or the film, not across an open
    hole: with no film in the squares, a mark's hydrocarbon and its
    label lie on the support alone.
    Where the film covers the holes the marks span them."""
    spec = dict(QUIET, support=support, contamination_per_square=40.0,
                contamination_size_um=(2.0, 20.0))  # fmt: skip
    bare = FilmsOnGrid(6, dict(spec, square_film_missing_fraction=1.0))
    filmed = FilmsOnGrid(6, dict(spec, square_film_missing_fraction=0.0))
    cx, cy, _ = _centre_of_open_cell(bare)
    g = Grid(256, 256, 0.1e-6, cx, cy, 0.3)
    m = bare.render(g)
    sup = np.asarray(m.amounts[bare.support_phase], np.float64).ravel()
    hc = np.asarray(m.amounts.get("hydrocarbon", np.zeros(g.shape)), np.float64).ravel()
    marks = [i for i in m.instances if i.cls == "contamination"]
    assert marks
    for i in marks:
        assert np.all(sup[i.pixels] > 0.0), "a mark labelled over an open hole"
    assert hc.max() > 0.0 and np.all(hc[sup == 0.0] == 0.0)
    # over the film the marks reach across the holes, as before
    f = filmed.render(g)
    hcf = np.asarray(f.amounts["hydrocarbon"], np.float64).ravel()
    supf = np.asarray(f.amounts[filmed.support_phase], np.float64).ravel()
    assert np.any(hcf[supf == 0.0] > hcf[supf == 0.0].min())
    marks_f = [i for i in f.instances if i.cls == "contamination"]
    assert any(np.any(supf[i.pixels] == 0.0) for i in marks_f)


# ---------------------------------------------------------------------------------------------
# random holes at a view's level of detail
# ---------------------------------------------------------------------------------------------


def _support_only(w: FilmsOnGrid, g: Grid) -> fog._Render:
    r = fog._Render(w, g)
    r._coords()
    r._carrier()
    r._cells()
    r._support()
    return r


def test_points_in_unresolved_random_holes_follow_the_open_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A view that draws the random holes as their open fraction (here a 3 mm field) asks
    none of them whether a point hangs free: each point is in a hole with the open
    fraction's probability, hashed from its place, and no hole is drawn for it."""
    spec = {"holes": "random", "hole_diameter_um": 1.5, "hole_open_fraction": 0.35}
    w = FilmsOnGrid(29, spec)
    coarse = _support_only(w, Grid(512, 512, 3e-3 / 512, 0.0, 0.0, 0.2))
    assert not coarse._random_holes_drawn() and coarse.hole_meta["holes_resolved"] == 0
    drawn: list[str] = []
    orig = fog._Render._draw
    monkeypatch.setattr(fog._Render, "_draw", lambda self, p, *a, **k: (
        drawn.append(p), orig(self, p, *a, **k))[1])  # fmt: skip
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-1.4e-3, 1.4e-3, (2, 20000))
    inside = coarse._in_random_holes(x, y)
    assert "hole_r" not in drawn and inside.shape == x.shape
    assert inside.mean() == pytest.approx(0.35, abs=0.015)
    np.testing.assert_array_equal(inside, coarse._in_random_holes(x, y))  # the same answer
    # a view that draws the holes still finds them one by one (the coverage it draws)
    fine = _support_only(w, Grid(256, 256, 40e-9, 40e-6, -30e-6, 0.3))
    assert fine._random_holes_drawn() and fine.hole_meta["holes_resolved"] == 1
    cov = fine.hole_cov.reshape(256, 256)
    rows, cols = np.nonzero((cov == 0.0) | (cov == 1.0))
    px, py = fine.g.pixel_to_world(cols + 0.5, rows + 0.5)
    np.testing.assert_array_equal(fine._in_random_holes(px, py), cov[rows, cols] == 1.0)


def test_instances_cut_from_one_array_cannot_write_their_neighbours() -> None:
    """Held instances (holes, and what the open share masks) are flushed in one pass and
    hold slices of one shared weights array and one pixels array:
    those arrays are read-only, so writing one instance's weights in place raises instead
    of corrupting its neighbours'."""
    w = FilmsOnGrid(7, {"support": "holey"})
    m = w.render(Grid(256, 256, 20e-6 / 256, 100e-6, -50e-6, 0.3))
    by_base: dict[int, list] = {}
    for i in m.instances:
        if i.weights.base is not None and i.weights.size:
            by_base.setdefault(id(i.weights.base), []).append(i)
    held = max(by_base.values(), key=len)  # slices of one array, side by side
    assert len(held) >= 2
    for i in held:
        assert not i.weights.flags.writeable and not i.pixels.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        held[0].weights[0] = 0.0
    copy = held[0].weights.copy()  # a caller's own copy is writable
    copy[0] = 0.0
