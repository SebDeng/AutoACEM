"""Finder carriers: the hole-glyph font and the finder template ``gilder_g200f1``, with the
labels they give a view (``finder.py``).

- the hole-glyph font and its matrices;
- what a view shows of a glyph (``parts_mask``, ``ink_in_frame``, the box offsets) under
  rotation and mirroring, against an independent raster;
- the view's address (``meta["address"]``): present with no glyph in view, JSON-serialisable,
  and consistent between overlapping views;
- the finder grid: 48 codes on their cells, standing on the bars, labelled per character;
- recorded worlds, bit for bit (``_finder_fingerprints``).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from _finder_fingerprints import CASES, fingerprint
from _platforms import recorded_here, structure
from autoacem_scene import finder
from autoacem_scene.render import render_view as _render_view
from autoacem_scene.types import Grid, StemDetector, StemOptics, StemResponse
from autoacem_scene.worlds import _hole_glyphs
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid

UM = 1e-6
A = 5.0  # the NH050D2 hole pitch, um
COUNTS = {"A": 10, "B": 12, "C": 8, "D": 11, "E": 11, "F": 9, "I": 9, "II": 16, "III": 23,
          "IV": 19, "V": 13, "VI": 19}  # fmt: skip
MATRICES = {
    "I": ("111", "010", "010", "010", "111"),
    "II": ("11111", "01010", "01010", "01010", "11111"),
    "III": ("1111111", "0101010", "0101010", "0101010", "1111111"),
    "E": ("111", "100", "111", "100", "111"),
    "F": ("111", "100", "111", "100", "100"),
}
STEM = StemOptics(300e3, 25e-3, (StemDetector("HAADF", 61e-3, 200e-3),), current_a=50e-12,
                  dwell_s=4e-6)  # fmt: skip
FOV = 22.4e-6  # the 300 kV STEM maximum field
QUIET = {"square_film_missing_fraction": 0.0, "contamination_per_square": 0.0}


@pytest.fixture(scope="module")
def f1() -> FilmsOnGrid:
    return FilmsOnGrid(5, {"carrier": "catalogue", "grid_template": "gilder_g200f1", **QUIET})


def _stem(world, g: Grid, seed: int = 0):
    return _render_view(world, g, "STEM", STEM, {"HAADF": StemResponse()},
                                np.random.default_rng(seed))  # fmt: skip


# ---------------------------------------------------------------------------------------------
# the font
# ---------------------------------------------------------------------------------------------


def test_the_nh050d2_font_holds_160_dots_and_its_matrices() -> None:
    font = _hole_glyphs.FONTS["norcada_nh050d2"]
    assert {k: g.n for k, g in font.glyphs.items()} == COUNTS
    assert sum(COUNTS.values()) == 160
    for name, rows in MATRICES.items():
        got, top_left, err = font[name].matrix(1.0)
        assert got == list(rows) and err < 1e-12, name
        again = _hole_glyphs.HoleGlyph.from_matrix(name, got, top_left)
        np.testing.assert_allclose(again.dots, font[name].dots, atol=1e-12)
    # the dotted strokes are not on a lattice of step one pitch
    assert all(font[n].matrix(1.0)[2] > 0.1 for n in ("A", "B", "C", "D", "IV", "V", "VI"))
    # mirrored IV is VI (the reason only F shows a chip's handedness on its own)
    iv, vi = font["IV"].dots.copy(), font["VI"].dots
    iv[:, 0] = -iv[:, 0]
    iv -= iv.mean(axis=0)
    vi = vi - vi.mean(axis=0)
    d = np.min(np.hypot(iv[:, None, 0] - vi[None, :, 0], iv[:, None, 1] - vi[None, :, 1]), axis=1)
    assert d.max() < 0.1
    with pytest.raises(ValueError):
        _hole_glyphs.HoleGlyph.from_matrix("x", ("10", "1"))


def test_the_hole_fonts_are_sourced_data() -> None:
    """The fonts are packaged data (``data/hole_fonts.json``), each with its source,
    not numbers in code; the loader refuses a glyph that is neither a matrix nor dots."""
    raw = json.loads(_hole_glyphs.TABLE_PATH.read_text(encoding="utf-8"))
    assert set(raw["fonts"]) == set(_hole_glyphs.FONTS)
    for e in raw["fonts"].values():
        assert e["source"].strip() and set(e["order"]) == set(e["glyphs"])
    assert not [k for k in vars(_hole_glyphs) if k.startswith("_NH050D2")]
    for bad in ({"source": "s", "glyphs": {"A": {"matrix": ["1"], "dots": [[0, 0]]}}},
                {"source": "s", "glyphs": {"A": {}}},
                {"glyphs": {"A": {"dots": [[0, 0]]}}},
                {"source": "s", "order": ["B"], "glyphs": {"A": {"dots": [[0, 0]]}}}):  # fmt: skip
        with pytest.raises((ValueError, KeyError)):
            _hole_glyphs._font("x", bad)


@pytest.mark.parametrize("weight", [-0.5, 1.0, 1.5])
def test_the_films_world_refuses_a_bad_glyph_share(weight: float) -> None:
    with pytest.raises(ValueError):
        FilmsOnGrid(0, {"placement_glyph_weight": weight})


@pytest.mark.parametrize("field", ["label_skip_blocks", "label_moves"])
def test_the_g200f1_refuses_blocks_off_its_array(field: str) -> None:
    from autoacem_scene.worlds import _grids

    geom = dict(_grids.table()["gilder_g200f1"].geometry)
    _grids.GridGeometry.from_dict(geom)
    bad = {"label_skip_blocks": "A1,Z9", "label_moves": "B1:2,0;A7:0,0"}[field]
    with pytest.raises(ValueError):
        _grids.GridGeometry.from_dict({**geom, field: bad})


# ---------------------------------------------------------------------------------------------
# what a view shows of a glyph
# ---------------------------------------------------------------------------------------------


def test_a_catalogue_finder_grid_oversamples_its_codes(f1: FilmsOnGrid) -> None:
    """On the G200F1 ``placement_glyph_weight`` centres that share of the views round its
    code characters (96 boxes) and leaves the cells the rest by area; at 0 the placement is
    the cells' alone, as on every other catalogue grid."""
    cells, area = f1.placement_boxes(), f1.placement_weights()
    w = FilmsOnGrid(5, {"carrier": "catalogue", "grid_template": "gilder_g200f1", **QUIET,
                        "placement_glyph_weight": 0.15})  # fmt: skip
    b, wt = w.placement_boxes(), w.placement_weights()
    assert b.shape[0] == cells.shape[0] + 96
    np.testing.assert_array_equal(b[: cells.shape[0]], cells)
    assert wt.sum() == pytest.approx(1.0) and wt[-96:].sum() == pytest.approx(0.15)
    np.testing.assert_allclose(wt[:-96], 0.85 * area / area.sum())
    np.testing.assert_allclose(b[-96:], w.finder_layout().placement_boxes())


# ---------------------------------------------------------------------------------------------
# the Gilder G200F1
# ---------------------------------------------------------------------------------------------


def test_the_g200f1_has_48_codes_on_their_cells(f1: FilmsOnGrid) -> None:
    c = f1._carrier
    fl = f1.finder_layout()
    assert fl is c.finder and fl.name == "gilder_g200f1"
    assert len(fl.blocks) == 54 and len(fl.glyphs) == 96
    codes = {g.address for g in fl.glyphs}
    want = ({f"A{k}" for k in range(2, 6)} | {f"{r}{k}" for r in "BCDEFG" for k in range(1, 7)}
            | {f"H{k}" for k in range(2, 6)} | {f"I{k}" for k in range(2, 6)})  # fmt: skip
    assert codes == want and len(codes) == 48
    assert {b.name for b in fl.blocks if not b.coded} == {"A1", "A6", "H1", "H6", "I1", "I6"}
    lat = c.lat
    moved = {"B1": (2, 0), "B6": (0, 0), "I2": (1, 1), "I5": (1, 1)}
    marks = [(a, t) for a, t in zip(c.glyphs.attrs, c.glyphs.text, strict=True)
             if a.get("finder_layout") == "gilder_g200f1"]  # fmt: skip
    assert len(marks) == 96
    for attrs, text in marks:
        code = attrs["address"]
        n, m = attrs["block_ix"], attrs["block_iy"]
        cc, cr = moved.get(code, (1, 0))
        assert (attrs["cell_ix"], attrs["cell_iy"]) == (3 * n + cc, 2 * m + cr)
        assert text == code[attrs["code_pos"]] and attrs["kind"] == "square_code"
    # each character stands on its cell's bottom bar, inside the cell's open width
    for g in fl.glyphs:
        attrs = next(a for a, _ in marks if a["glyph_id"] == g.glyph_id)
        u0, v0, u1, _ = (float(t) for t in lat.frame_box(attrs["cell_ix"], attrs["cell_iy"]))
        pts = np.concatenate(g.polys_m)
        uu, vv = lat.to_frame(pts[:, 0], pts[:, 1])
        assert u0 < uu.min() and uu.max() < u1
        stroke = 0.25 * 10 * 40 * UM / (10 * 1.25)
        assert vv.min() == pytest.approx(v0 - 0.5 * stroke, abs=0.05 * UM)
        assert 35 * UM < vv.max() - vv.min() < 45 * UM
    # the block E row holds the grid's centre, and the centre's ring is a thick x thin crossing
    assert lat.ax.bar_w(0) == pytest.approx(35 * UM) and lat.ay.bar_w(-1) == pytest.approx(25 * UM)
    assert lat.ay.o + (-1) * lat.ay.p == pytest.approx(0.0)
    a = finder.view_address(fl, Grid(8, 8, UM, 0.0, 0.0))
    assert a["block"] in ("E3", "E4") and a["on_bar"] == 1
    a = finder.view_address(fl, Grid(8, 8, UM, 62.5 * UM, -62.5 * UM))
    assert (a["block"], a["cell"], a["where"]) == ("E4", "left-bottom", "open")


def test_the_g200f1_address_follows_the_bars_beyond_its_array(f1: FilmsOnGrid) -> None:
    """Across the whole disc, inside the named 6 x 9 blocks and in the open field beyond them
    (about a tenth of it): ``where`` says metal ("bar", "glyph", "rim") exactly where the
    world draws metal, and the cell and its offset are the mesh's own."""
    fl = f1.finder_layout()
    lat = f1._carrier.lat
    rng = np.random.default_rng(4)
    beyond = 0
    for _ in range(300):
        rad, th = 1.4e-3 * math.sqrt(rng.uniform()), rng.uniform(0.0, 2 * math.pi)
        x, y = rad * math.cos(th), rad * math.sin(th)
        a = finder.view_address(fl, Grid(1, 1, 1e-8, x, y))
        if a["where"] == "mark":
            continue
        metal = float(f1.render(Grid(1, 1, 1e-8, x, y)).opaque.mean()) > 0.5
        assert metal == (a["where"] in ("bar", "glyph", "rim")), (x, y, a["where"])
        if a["where"] in ("open", "bar"):
            beyond += a["outside_array"]
            # the cell's centre from the mesh itself, as read
            i, j = lat.cell_of(np.array([x]), np.array([y]))
            u0, v0, u1, v1 = (float(t) for t in lat.frame_box(i[0], j[0], full=True))
            cu, cv = fl.to_read(*lat.to_world(0.5 * (u0 + u1), 0.5 * (v0 + v1)))
            u, v = fl.to_read(x, y)
            assert a["cell_offset_um"] == pytest.approx(
                [(float(u) - float(cu)) / UM, (float(v) - float(cv)) / UM], abs=1e-6)
    assert beyond > 10


def _metal(w: FilmsOnGrid, x_um: float, y_um: float) -> bool:
    return float(w.render(Grid(1, 1, 1e-8, x_um * UM, y_um * UM)).opaque.mean()) > 0.5


def test_the_g200f1_centre_pad_shows_mirror_and_turn(f1: FilmsOnGrid) -> None:
    """The centre mark is an asymmetric pad on the thick x thin crossing: a
    45-degree roof left of the thick bar above the thin one and none right of it, a block
    below cut at its bottom-right corner, a hole through the crossing; so it is not its own
    mirror image, and a view centred in it reads "mark"."""
    fl = f1.finder_layout()
    assert f1._carrier.geom.centre_mark == "pad"
    assert _metal(f1, -30.0, 20.0) and not _metal(f1, 30.0, 20.0)  # the roof, its mirror
    assert _metal(f1, 35.0, -30.0) and not _metal(f1, 46.0, -47.0)  # the block, its cut corner
    assert _metal(f1, -46.0, -47.0)  # no cut at the bottom left
    assert not _metal(f1, 0.0, 0.0) and _metal(f1, 0.0, 12.0)  # the hole through the crossing
    # handedness: the metal on a grid of points round the centre is not its mirror image
    pts = [(x, y) for x in (-40.0, -25.0, 25.0, 40.0) for y in (-40.0, -25.0, 20.0, 30.0)]
    assert any(_metal(f1, x, y) != _metal(f1, -x, y) for x, y in pts)
    assert any(_metal(f1, x, y) != _metal(f1, x, -y) for x, y in pts)
    for x, y in ((-30.0, 20.0), (0.0, 0.0), (35.0, -30.0)):
        assert finder.view_address(fl, Grid(4, 4, 1e-7, x * UM, y * UM))["where"] == "mark"
    assert finder.view_address(fl, Grid(4, 4, 1e-7, 30 * UM, 20 * UM))["where"] == "open"


def test_the_g200f1_rim_mark_is_a_half_arrow_over_the_centre_bar(f1: FilmsOnGrid) -> None:
    """The rim mark: a stem cut through the rim on the thick vertical bar's line, its barb on
    the right as read, about 145 um tall midway across the rim, read as "mark"."""
    c = f1._carrier
    fl = f1.finder_layout()
    lo, hi = c._band(math.pi / 2)
    _, poly = next(m for m in fl.marks if m[0] == "rim")
    xs, ys = poly[:, 0] / UM, poly[:, 1] / UM
    foot = xs[np.abs(ys - ys.min()) < 1e-6]  # the stem's foot, centred on the bar's line
    assert foot.size == 2 and foot.mean() == pytest.approx(0.0, abs=1e-6)
    assert foot.max() - foot.min() == pytest.approx(0.342 * 145.0, rel=1e-3)
    assert ys.max() - ys.min() == pytest.approx(145.0, rel=1e-9)
    assert ys.min() - lo / UM > 30.0 and hi / UM - ys.max() > 30.0  # midway across the rim
    stem = 0.5 * (ys.min() + ys.max())
    assert not _metal(f1, 0.0, stem) and not _metal(f1, -20.0, stem - 40.0)  # the stem, cut
    assert _metal(f1, -35.0, stem)  # left of the stem: rim
    barb = ys.max() - 0.5 * (ys.max() - ys.min())  # just above the barb's flat underside
    assert not _metal(f1, 40.0, barb + 5.0) and _metal(f1, -40.0, barb + 5.0)  # handed
    a = finder.view_address(fl, Grid(4, 4, 1e-7, 0.0, stem * UM))
    assert a["where"] == "mark"


@pytest.mark.parametrize(
    "bad",
    [
        {"centre_pad_chamfers": "0.7,0.5,0,0"},
        {"centre_pad_chamfers": "0.3,0.3,0.3"},
        {"centre_pad_hole_um": 200.0},
        {"centre_mark": "ring", "centre_clear_um": 20.0},  # chamfers without a pad
        {"rim_mark_poly": "0,0; 1,1"},
        {"rim_mark": "flag"},  # a polygon without rim_mark "poly"
    ],
)
def test_bad_pads_and_rim_polygons_are_refused(bad: dict) -> None:
    from autoacem_scene.worlds import _grids

    geom = dict(_grids.table()["gilder_g200f1"].geometry)
    with pytest.raises(ValueError):
        _grids.GridGeometry.from_dict({**geom, **bad})


def test_smooth_strokes_round_and_refine_and_stay_exact() -> None:
    """The smooth stroke options: every piece stays convex; finer arcs give an "O" its ring's
    area to the chords' sag; a rounded corner of radius r
    takes off exactly r^2 (1 - 2 sin(pi/8)) (its four chords), eight of them on an "I"; the
    smooth "3" has a middle arm left of its junction; and the defaults are the font's own."""
    from autoacem_scene.worlds import _glyphs as G

    st, r = 0.25, 0.3
    for ch in "ABCDEFGHI0123456789":
        g = G.glyph(ch, st, False, 16, r, "smooth")
        for poly in g.polys:
            d = np.roll(poly, -1, axis=0) - poly
            cr = d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1)
            assert np.all(cr >= -1e-12) or np.all(cr <= 1e-12), ch
        a, b = G.glyph(ch, st), G.glyph(ch, st, False, 4, 0.0, "")
        assert len(a.polys) == len(b.polys) and all(
            np.array_equal(x, y) for x, y in zip(a.polys, b.polys, strict=True))  # fmt: skip
    plain, smooth = G.glyph("I", st), G.glyph("I", st, False, 16, r)
    assert plain.area - smooth.area == pytest.approx(8 * r * r * (1 - 2 * math.sin(math.pi / 8)))
    # "O": centre (3, 5), radii 3 and 5, stroke 2.5: the outer contour 1.25 out
    # an "O" (radii 3 and 5, stroke 2.5) is two N-gons inscribed in ellipses, of area
    # (N / 2) sin(2 pi / N) a b: 1.6e-3 short of the ring at 64 chords, 2.6e-2 at the font's 16
    ring = 4.25 * 6.25 - 1.75 * 3.75
    for seg, n in ((16, 64), (4, 16)):
        want = 0.5 * n * math.sin(2 * math.pi / n) * ring
        assert G.glyph("O", st, False, seg).area == pytest.approx(want, rel=1e-9)
    three = G.glyph("3", st, False, 16, r, "smooth")
    inside = lambda g, x, y: sum(s for p, s in zip(g.polys, g.signs, strict=True)
                                 if finder._in_polygon(x, y, p))  # fmt: skip
    assert inside(three, 1.8, 5.0) == 1 and inside(G.glyph("3", st), 1.8, 5.0) == 0
    with pytest.raises(ValueError):
        G.glyph("3", st, False, 4, 0.0, "nope")


def test_the_g200f1_codes_render_as_their_layout_ink(f1: FilmsOnGrid) -> None:
    """The smooth codes are drawn as the finder layout's ink polygons say: at 50 nm a pixel the
    metal over a code's cell (above its bar) is the ink to a pixel's rim."""
    fl = f1.finder_layout()
    g = next(gl for gl in fl.glyphs if gl.address == "C3" and gl.char == "3")
    u0, v0, u1, v1 = g.box
    cx, cy = fl.from_read(0.5 * (u0 + u1), 0.5 * (v0 + v1))
    n = 640
    grid = Grid(n, n, 50e-9, float(cx), float(cy), 0.0, True)
    metal = f1.render(grid).opaque.ravel() > 0.5
    cc, rr = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    X, Y = grid.pixel_to_world(cc.ravel(), rr.ravel())
    U, V = fl.to_read(X, Y)
    above = V < v1 - 5 * UM  # clear of the bar the code stands on
    ink = np.zeros(X.size)
    for p, s in zip(g.polys_m, g.signs, strict=True):
        ink += s * _in_convex(X, Y, p)
    ink = ink > 0.5
    differ = np.count_nonzero((metal != ink) & above & (np.abs(U - 0.5 * (u0 + u1)) < 0.5 * (u1 - u0)))
    assert differ < 0.004 * np.count_nonzero(ink & above)


def test_a_point_on_a_code_reads_glyph(f1: FilmsOnGrid) -> None:
    fl = f1.finder_layout()
    g = next(gl for gl in fl.glyphs if gl.address == "C3" and gl.code_pos == 0)
    p0 = next(p for p, s in zip(g.polys_m, g.signs, strict=True) if s > 0)
    x, y = (float(t) for t in p0.mean(axis=0))
    a = finder.view_address(fl, Grid(4, 4, 1e-7, x, y))
    assert a["where"] == "glyph" and fl.on_ink(*fl.to_read(x, y)) == g.glyph_id
    assert float(f1.render(Grid(1, 1, 1e-8, x, y)).opaque.mean()) > 0.5


def test_a_code_close_up_labels_its_characters(f1: FilmsOnGrid) -> None:
    fl = f1.finder_layout()
    e4 = [g for g in fl.glyphs if g.address == "E4"]
    u = 0.5 * (e4[0].box[0] + e4[1].box[2])
    v = 0.5 * (e4[0].box[1] + e4[0].box[3])
    x, y = fl.from_read(u, v)
    for rot, mir in ((0.0, True), (1.0, False)):
        grid = Grid(256, 256, FOV / 256, float(x), float(y), rot, mir)
        view = _stem(f1, grid)
        marks = {i.attrs["char"]: i for i in view.instances if i.cls == "finder_mark"}
        assert set(marks) == {"E", "4"}
        for ch, m in marks.items():
            g = next(gl for gl in e4 if gl.char == ch)
            assert (m.attrs["address"], m.attrs["addr_row"], m.attrs["addr_col"]) == ("E4", 4, 3)
            assert m.attrs["code_pos"] == (0 if ch == "E" else 1)
            # the frame's share of the ink against a fine raster of the ink polygons
            cols, rows = np.meshgrid((np.arange(1024) + 0.5) / 4, (np.arange(1024) + 0.5) / 4)
            X, Y = grid.pixel_to_world(cols.ravel(), rows.ravel())
            ink = np.zeros(X.size)
            for p, s in zip(g.polys_m, g.signs, strict=True):
                ink += s * _in_convex(X, Y, p)
            inside = float(ink.sum()) * (grid.pixel_m / 4) ** 2
            total = sum(s * abs(_shoelace(p)) for p, s in zip(g.polys_m, g.signs, strict=True))
            assert m.attrs["ink_in_frame"] == pytest.approx(inside / total, abs=0.01)
        a = view.meta["address"]
        assert (a["block"], a["cell"]) == ("E4", "centre-bottom")
        assert a["nearest_glyph"]["address"] == "E4" and set(a["glyphs_in_view"]) == {
            g.glyph_id for g in e4}  # fmt: skip


def _shoelace(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _in_convex(x: np.ndarray, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Points inside a convex polygon (either orientation)."""
    sign = 1.0 if _shoelace(p) > 0 else -1.0
    inside = np.ones(x.shape, dtype=bool)
    for k in range(len(p)):
        ax, ay = p[k]
        bx, by = p[(k + 1) % len(p)]
        inside &= sign * ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) >= 0.0
    return inside.astype(np.float64)


# ---------------------------------------------------------------------------------------------
# everything else, bit for bit
# ---------------------------------------------------------------------------------------------

#: Digests of the cases of ``_finder_fingerprints``, recorded on the platform that
#: ``_platforms`` names.
BASE = {
    "films_asbestos_index/0": "be49fa0935d1875e",
    "films_asbestos_index/1": "9d5d880d78191ac3",
    "films_london_h2/0": "1ec5c52ec4d2de0d",
    "films_london_h2/1": "a588d9f8f9bbd70c",
    "films_gilder_f1_150/0": "5cf182768e3ea16a",
}


#: What every platform holds of the cases above (``_platforms``): a world's instance tree
#: (ids, parents, classes). Compared where BASE's bytes are not.
CONTRACT = {
    "films_asbestos_index/0": "712a3cacf1abeb54",
    "films_asbestos_index/1": "eefb699f514a6772",
    "films_london_h2/0": "7624efe962ed9ad4",
    "films_london_h2/1": "4ece555a5e737c4a",
    "films_gilder_f1_150/0": "7318e32cdd651fba",
}


@pytest.mark.parametrize("case", [c[0] for c in CASES])
def test_worlds_from_before_are_bit_identical(case: str) -> None:
    _, make, grids = next(c for c in CASES if c[0] == case)
    w = make()
    for k, g in enumerate(grids):
        mm = w.render(g)
        if recorded_here():
            assert fingerprint(mm) == BASE[f"{case}/{k}"], (case, k)
        else:
            assert structure(mm.instances) == CONTRACT[f"{case}/{k}"], (case, k)
