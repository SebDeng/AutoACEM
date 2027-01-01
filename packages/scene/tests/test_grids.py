"""The grid catalogue: every standard, finder and specialty grid of the packaged template
table (``data/grid_templates.json``) as a films-world carrier.

Each template builds and renders (contract, labels); a world is deterministic and its views agree
(overlapping, rotated, mirrored); the open and bar areas, opening counts and finder labels follow
the template's numbers; every mark changes the image by exactly the ink its label holds, at any
pixel; glyphs keep their exact ink area at every pixel size; the mesh and chip carriers ignore the
catalogue's fields; and a 512^2 view's cost is
reported (slow).
"""

from __future__ import annotations

import math
import re
from dataclasses import fields
from typing import Any

import numpy as np
import pytest

from _timing import Clock
from _world_contract import check_map
from autoacem_scene import labels
from autoacem_scene.render import TEM_CHANNEL
from autoacem_scene.render import render_view as _render_view
from autoacem_scene.types import CameraResponse, Grid, MaterialMap, TemOptics
from autoacem_scene.worlds import _glyphs, _grids
from autoacem_scene.worlds import films_on_grid as fog
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid, FilmsOnGridSpec, spec_key_problem

UM = 1e-6
#: Films features kept away: these tests look at the carrier.
QUIET = {"square_film_missing_fraction": 0.05, "contamination_per_square": 0.0}
BARE = {"support": "none", "square_film_missing_fraction": 0.0, "contamination_per_square": 0.0}
MARKS = ("finder_mark", "orientation_mark")
TABLE = {name: dict(e.geometry) for name, e in _grids.table().items()}
NAMES = sorted(TABLE)
FINDERS = sorted(n for n, e in TABLE.items() if e.get("finder", "none") != "none")
_GEOM = {f.name for f in fields(_grids.GridGeometry)}


def _spec(name: str, **extra: object) -> dict:
    """A films spec drawing template ``name``; geometry fields in ``extra`` override the
    template's (as ``grid_templates.<name>.<field>`` keys), the rest are spec fields."""
    spec: dict = {"carrier": "catalogue", "grid_template": name, **QUIET}
    for k, v in extra.items():
        spec[f"grid_templates.{name}.{k}" if k in _GEOM else k] = v
    return spec


def _world(name: str, seed: int = 5, **extra: object) -> FilmsOnGrid:
    return FilmsOnGrid(seed, FilmsOnGridSpec.from_dict(_spec(name, **extra)))


def _whole(w: FilmsOnGrid, n: int = 128) -> Grid:
    return Grid(n, n, 2.1 * w._carrier.r_out / n)


def _marks(mm: MaterialMap, cls: str = "finder_mark") -> list:
    return [i for i in mm.instances if i.cls == cls]


def _block_mean(a: np.ndarray, k: int) -> np.ndarray:
    ny, nx = a.shape
    return a.reshape(ny // k, k, nx // k, k).mean(axis=(1, 3))


def _area_um2(mm: MaterialMap, a: np.ndarray) -> float:
    return float(np.asarray(a, dtype=np.float64).sum()) * (mm.grid.pixel_m / UM) ** 2


def _open_area_um2(mm: MaterialMap) -> float:
    """The open area (um^2) the films cells (squares, slots) hold in a view."""
    p2 = (mm.grid.pixel_m / UM) ** 2
    return sum(float(i.weights.sum(dtype=np.float64)) for i in mm.instances
               if i.cls in ("square", "slot")) * p2  # fmt: skip


def _weight_um2(mm: MaterialMap, inst: object) -> float:
    return float(inst.weights.sum(dtype=np.float64)) * (mm.grid.pixel_m / UM) ** 2  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------------------------
# the table and the spec
# ---------------------------------------------------------------------------------------------


def test_the_table_holds_every_kind() -> None:
    kinds = {e["kind"] for e in TABLE.values()}
    assert kinds == set(_grids.KINDS)
    for name, entry in TABLE.items():
        assert _grids.GridGeometry.from_dict(entry, name).kind in _grids.KINDS


@pytest.mark.parametrize("carrier", ["mesh", "chip"])
def test_mesh_and_chip_carriers_ignore_the_catalogue_fields(carrier: str) -> None:
    """The catalogue's fields change nothing of the other carriers: same arrays, same labels."""
    g = Grid(96, 96, 0.5e-6, 120e-6, -60e-6, 0.4) if carrier == "mesh" else Grid(96, 96, 2e-6)
    a = FilmsOnGrid(9, {"carrier": carrier}).render(g)
    b = FilmsOnGrid(9, FilmsOnGridSpec.from_dict({
        "carrier": carrier, "grid_template": "london_h7", "grid_layout_scale": 1.05,
        "grid_mark_scale": 0.9, "grid_templates.london_h7.glyph_um": 50.0})).render(g)  # fmt: skip
    assert a.amounts.keys() == b.amounts.keys()
    for k in a.amounts:
        assert np.array_equal(a.amounts[k], b.amounts[k])
    assert np.array_equal(a.opaque, b.opaque)
    assert [(i.id, i.cls, i.attrs) for i in a.instances] == [
        (i.id, i.cls, i.attrs) for i in b.instances
    ]
    assert FilmsOnGridSpec().carrier == "mesh"


def test_the_spec_round_trips_with_template_overrides() -> None:
    d = {"carrier": "catalogue", "grid_template": "sem_finder",
         "grid_templates": {"sem_finder": {"pitch_um": 400.0}, "chien": {"hole_um": 2000.0}}}  # fmt: skip
    s = FilmsOnGridSpec.from_dict(d)
    assert isinstance(s.grid_templates, str)
    assert FilmsOnGridSpec.from_dict(s.to_dict()) == s
    assert hash(s) == hash(FilmsOnGridSpec.from_dict(s.to_dict()))
    # dotted keys set one field of one template, define a new one, or drop overrides
    t = FilmsOnGridSpec.from_dict(dict(d, **{"grid_templates.sem_finder.bar_um": 70.0,
                                             "grid_templates.extra.kind": "aperture",
                                             "grid_templates.chien": None}))  # fmt: skip
    ov = _grids.overrides(t.grid_templates)
    assert set(ov) == {"sem_finder", "extra"}
    assert ov["sem_finder"] == {"pitch_um": 400.0, "bar_um": 70.0}
    g = _grids.resolve(t)[1]
    assert (g.pitch_um, g.bar_um, g.field_cols) == (400.0, 70.0, 5)
    assert _grids.resolve(FilmsOnGridSpec.from_dict(dict(
        t.to_dict(), grid_template="extra")))[1].kind == "aperture"  # fmt: skip
    assert spec_key_problem("grid_templates.chien.pitch_um") is None
    assert "bogus" in str(spec_key_problem("grid_templates.chien.bogus"))
    # a kind's name draws the generic shape (no catalogue numbers)
    assert FilmsOnGrid(1, {"carrier": "catalogue", "grid_template": "ring"}).render(
        Grid(32, 32, 100e-6)
    ).instances


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ({"kind": "lattice"}, "kind"),
        ({"pitch_um": 50.0, "bar_um": 60.0}, "bar_um"),
        ({"rim_text": "gvpb"}, "font"),
        ({"centre_mark": "ring", "centre_mark_um": 50.0, "centre_clear_um": 60.0}, "ring"),
        ({"kind": "holes", "hole_um": 100.0, "hole_pitch_um": 140.0, "centre_hole_um": 200.0},
         "centre hole"),
        ({"kind": "slots", "slot_count": 3, "slot_widths_um": "100,200"}, "slot_widths_um"),
        ({"kind": "aperture", "hole_um": 1000.0, "hole_flat_um": 600.0}, "hole_flat_um"),
        ({"label_skip": "o"}, "label_skip"),
        ({"finder": "cells+spiral"}, "finder mode"),
        ({"field": "box"}, "field_cols"),
        ({"kind": "slots", "angle_deg": 10.0}, "angle_deg"),
        ({"lattice": "hex", "shift": 0.5}, "shift"),
        ({"label_style": "ring"}, "label_ring_um"),
        ({"rim_marks": "flat@10"}, "rim_marks"),
        ({"label_rows": "A b"}, "label_rows"),
        ({"code_lsb": "middle"}, "code_lsb"),
    ],
)  # fmt: skip
def test_bad_geometry_is_refused(entry: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        FilmsOnGridSpec.from_dict({"carrier": "catalogue", "grid_template": "t",
                                   "grid_templates": {"t": entry}})  # fmt: skip


def test_an_unknown_template_name_is_refused_for_every_carrier() -> None:
    for carrier in ("catalogue", "mesh"):
        with pytest.raises(ValueError, match="neither a template nor a kind"):
            FilmsOnGridSpec(carrier=carrier, grid_template="nope")
    with pytest.raises(ValueError, match="grid_layout_scale"):
        FilmsOnGridSpec(carrier="catalogue", grid_template="square_100", grid_layout_scale=0.0)


def test_kind_defaults_are_not_catalogue_numbers() -> None:
    """A bare kind draws generic shapes: no catalogue template's numbers live in code."""
    d = {f.name: f.default for f in fields(_grids.GridGeometry)}
    for e in TABLE.values():
        for k in ("slot_width_um", "slot_length_um", "hole_um", "hole_pitch_um", "ring_um",
                  "ring_width_um", "cut_width_um", "cut_depth_um", "well_um"):  # fmt: skip
            if k in e and e[k] not in (0, 0.0):
                assert d[k] != e[k], (k, e[k])


# ---------------------------------------------------------------------------------------------
# every template renders
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_every_template_renders_a_whole_grid(name: str) -> None:
    w = _world(name)
    g = _whole(w)
    mm = w.render(g)
    check_map(mm, w.phases(), labels.VOCABULARY)
    assert 0.02 < float(mm.opaque.mean()) < 0.8
    roots = [i for i in mm.instances if i.parent_id == 0]
    assert [i.cls for i in roots] == ["grid_bar"]
    grid_id = roots[0].id
    assert roots[0].attrs["template"] == name
    for inst in mm.instances:
        if inst.cls in MARKS:
            assert inst.parent_id == grid_id
        if inst.cls == "finder_mark":
            assert inst.attrs["text"] and inst.attrs["label"].startswith(TABLE[name].get("code", ""))
    entry = TABLE[name]
    if entry.get("finder", "none") != "none" or entry.get("kind") == "wells":
        assert _marks(mm), "a finder grid labels its marks"
    if entry["kind"] in ("slots", "aperture", "holes", "ring", "selective"):
        assert {i.cls for i in mm.instances} >= {"slot"}
    elif entry["kind"] != "wells":
        assert {i.cls for i in mm.instances} >= {"square"}


# ---------------------------------------------------------------------------------------------
# one world, many views
# ---------------------------------------------------------------------------------------------


def test_render_is_deterministic_and_seeded() -> None:
    g = Grid(160, 160, 2e-6, -300e-6, 450e-6, 0.3)
    a = _world("maxtaform_finder", 4).render(g)
    w = _world("maxtaform_finder", 4)
    for b in (w.render(g), w.render(g)):
        assert np.array_equal(a.opaque, b.opaque)
        assert a.amounts.keys() == b.amounts.keys()
        assert all(np.array_equal(a.amounts[k], b.amounts[k]) for k in a.amounts)
        assert [(i.id, i.cls, i.attrs) for i in a.instances] == [
            (i.id, i.cls, i.attrs) for i in b.instances
        ]
        for i, j in zip(a.instances, b.instances, strict=True):
            assert np.array_equal(i.pixels, j.pixels) and np.array_equal(i.weights, j.weights)
    # the carrier is the template's alone; the films on it are the seed's
    c = _world("maxtaform_finder", 5).render(g)
    assert np.array_equal(a.opaque, c.opaque)
    assert not np.array_equal(a.amounts["a-C"], c.amounts["a-C"])
    # the closed folding grid's second leaf lies where the seed puts it
    f1 = _world("folding_50", 1).render(Grid(64, 64, 20e-6))
    f2 = _world("folding_50", 2).render(Grid(64, 64, 20e-6))
    assert not np.array_equal(f1.opaque, f2.opaque)


#: (template, centre um, coarse pixel um): a view over marks, boundaries or openings.
OVERLAP = [
    ("london_h7", (63.0 * 3 + 30.0, 63.0 * 3 + 10.0), 0.4),
    ("parallel_quadrants_gvpb", (0.0, 0.0), 2.0),
    ("maxtaform_finder", (0.0, -1300.0), 3.0),
    ("selective_7", (217.0, 0.0), 2.0),
    ("round_holes_140", (0.0, 0.0), 1.0),
    ("folding_50", (300.0, -200.0), 2.0),
    ("hex_100", (250.0, 125.0), 1.5),
    ("chien", (1400.0, 300.0), 2.0),
    ("embra_finder", (-260.0, 520.0), 1.0),
    ("square_200_centre_mark", (0.0, 0.0), 1.0),
    ("sem_finder", (-1200.0, 0.0), 2.0),
]


@pytest.mark.parametrize(("name", "c", "px"), OVERLAP)
@pytest.mark.parametrize("rot", [0.0, 0.45])
def test_overlapping_views_agree_after_area_averaging(
    name: str, c: tuple[float, float], px: float, rot: float
) -> None:
    w = _world(name)
    coarse = Grid(100, 100, px * UM, c[0] * UM, c[1] * UM, rot)
    cx, cy = coarse.pixel_to_world(40.0, 55.0)
    fine = Grid(200, 200, px * UM / 5, float(cx), float(cy), rot)
    mc, mf = w.render(coarse), w.render(fine)
    # the fine view covers coarse columns 20..60 and rows 35..75
    a = mc.opaque[35:75, 20:60].astype(np.float64)
    b = _block_mean(mf.opaque.astype(np.float64), 5)
    assert np.abs(a - b).max() < 0.03
    assert abs(a.mean() - b.mean()) < 2e-3
    # and every mark's area in the overlap, wherever it lies
    for cls in MARKS:
        ids = {i.id for i in _marks(mf, cls)} & {i.id for i in _marks(mc, cls)}
        for iid in ids:
            fi = next(i for i in mf.instances if i.id == iid)
            ci = next(i for i in mc.instances if i.id == iid)
            pf = (fi.pixels // fine.nx) // 5 + 35, (fi.pixels % fine.nx) // 5 + 20
            inside = np.zeros(coarse.shape, bool)
            inside[pf] = True
            if np.all(inside.ravel()[ci.pixels]):  # the mark lies wholly in the overlap
                af = float(fi.weights.sum(dtype=np.float64)) / 25
                ac = float(ci.weights.sum(dtype=np.float64))
                assert ac == pytest.approx(af, rel=0.02, abs=0.5), (cls, iid)


def test_marks_on_bars_agree_across_pixels_within_the_composition_bound() -> None:
    """Metal standing on bars (London HF15's rings on crossings) is composed per pixel from
    coverages alone: a coarse view agrees with a fine one's block means to within the
    composition's bound (half the gap between independent and nested overlap), and in its
    mean exactly."""
    w = _world("london_hf15")
    for rot in (0.0, 0.45):
        coarse = Grid(100, 100, 1.5 * UM, 188.0 * UM, 188.0 * UM, rot)
        cx, cy = coarse.pixel_to_world(40.0, 55.0)
        fine = Grid(200, 200, 0.3 * UM, float(cx), float(cy), rot)
        a = w.render(coarse).opaque[35:75, 20:60].astype(np.float64)
        b = _block_mean(w.render(fine).opaque.astype(np.float64), 5)
        assert np.abs(a - b).max() < 0.08
        assert abs(a.mean() - b.mean()) < 2e-3


def _mark_centre(w: FilmsOnGrid, label: str) -> tuple[float, float]:
    """World centre (m) of the mark labelled ``label`` (a glyph string, or a shape)."""
    c = w._carrier
    for k in range(c.glyphs.n):
        if c.glyphs.attrs[k].get("label") == label:
            return float(c.glyphs.X[k]), float(c.glyphs.Y[k])
    sh = next(s for s in c.shapes if s.attrs.get("label") == label)
    return 0.5 * (sh.box[0] + sh.box[2]), 0.5 * (sh.box[1] + sh.box[3])


@pytest.mark.parametrize(("rot", "mirror"), [(1.0, False), (2.4, True)])
@pytest.mark.parametrize(
    ("name", "label"),
    [("alphanumeric_15", "F4 col C"), ("gilder_f1_150", "G150F1 40"),
     ("square_200_centre_mark", None), ("maxtaform_finder", "MF P"), ("london_h2", "H2 W")],
)  # fmt: skip
def test_a_rotated_or_mirrored_view_sees_the_same_grid(
    name: str, label: str | None, rot: float, mirror: bool
) -> None:
    w = _world(name)
    c = (0.0, 0.0) if label is None else _mark_centre(w, label)
    a = Grid(300, 300, 2.0 * UM, *c)
    b = Grid(300, 300, 2.0 * UM, *c, rot, mirror)
    ma, mb = w.render(a), w.render(b)
    r = 0.45 * a.fov_x_m

    def inside(g: Grid) -> np.ndarray:
        j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
        x, y = g.pixel_to_world(j, i)
        return np.hypot(x - c[0], y - c[1]) < r

    oa = float(ma.opaque[inside(a)].sum(dtype=np.float64))
    ob = float(mb.opaque[inside(b)].sum(dtype=np.float64))
    assert ob == pytest.approx(oa, rel=0.01)

    def whole_marks(mm: MaterialMap, g: Grid) -> dict[int, float]:
        m = inside(g).ravel()
        return {i.id: float(i.weights.sum(dtype=np.float64)) for i in mm.instances
                if i.cls in MARKS and np.all(m[i.pixels])}  # fmt: skip

    fa, fb = whole_marks(ma, a), whole_marks(mb, b)
    assert fa and set(fa) == set(fb)
    for k in fa:
        assert fb[k] == pytest.approx(fa[k], rel=0.01, abs=0.5)


@pytest.mark.parametrize(
    ("name", "kind", "want_um2"),
    [
        # a flat 200 um deep: the circular segment it removes
        ("sem_finder", "flat", None),
        ("asbestos_index", "notch", None),  # its rim widened: the notch then removes metal only
        ("pinpointer_400", "round_notch", None),
        ("serial_section_frame", "chamfer", 0.5 * 500.0**2),
        ("tabbed_200", "tab", None),
        ("compustage_slot", "foot", None),
    ],
)


@pytest.mark.parametrize("rot", [0.0, 0.7])
def test_an_outline_mark_is_labelled_by_the_metal_it_removes_or_adds(
    name: str, kind: str, want_um2: float | None, rot: float
) -> None:
    """A notch's, flat's or chamfer's label is the metal it takes from the outline (none of
    it in the vacuum round the grid), a tab's or foot's the metal it adds beyond the disc:
    the same whatever the view's turn, and what the image loses or gains."""
    geom = {"rim_um": 300.0} if name == "asbestos_index" else {}
    w = _world(name, **BARE, **geom)
    plain = {"sem_finder": {"rim_mark": "none"}, "asbestos_index": {"rim_mark": "none"},
             "pinpointer_400": {"rim_mark": "none"}, "serial_section_frame": {"chamfer_um": 0.0},
             "tabbed_200": {"tab_length_um": 0.0},
             "compustage_slot": {"foot_um": 0.0}}[name]  # fmt: skip
    g = Grid(400, 400, 2.4 * w._carrier.r_out / 400, 0.0, 0.0, rot)
    mm = w.render(g)
    mark = next(i for i in _marks(mm, "orientation_mark") if i.attrs["kind"] == kind)
    without = _world(name, **BARE, **geom, **plain).render(g)
    delta = _area_um2(mm, without.opaque.astype(np.float64) - mm.opaque.astype(np.float64))
    lab = _weight_um2(mm, mark)
    sign = -1.0 if kind in ("tab", "foot") else 1.0
    assert sign * delta == pytest.approx(lab, rel=0.01)
    if want_um2 is not None:
        assert lab == pytest.approx(want_um2, rel=0.01)
    if kind == "flat":
        R, d = 1525.0, 200.0
        seg = R * R * math.acos((R - d) / R) - (R - d) * math.sqrt(2 * R * d - d * d)
        assert lab == pytest.approx(0.5 * seg, rel=0.01)  # the flat is one side of its angle


# ---------------------------------------------------------------------------------------------
# the numbers: open and bar areas, counts, labels
# ---------------------------------------------------------------------------------------------


def _bar_length(lo: float, hi: float, axis: tuple | None) -> float:
    """Length of [lo, hi] (um) under bars: ``axis`` (pitch, origin, widths of one block)."""
    if axis is None:
        return 0.0
    p, o, ws = axis
    k = len(ws)
    total = 0.0
    for n in range(math.floor((lo - o) / p) - 2, math.ceil((hi - o) / p) + 3):
        w = ws[n % k]
        c = o + n * p
        total += max(0.0, min(hi, c + w / 2) - max(lo, c - w / 2))
    return total


#: (template, x range um, y range um, bars across x, bars across y): windows inside the
#: field, away from the marks; the bars of an axis as (pitch, origin, block widths).
LATTICES = [
    ("square_100", (250.0, 750.0), (-500.0, 0.0), (250, 0, [45]), (250, 0, [45])),
    ("rectangular_300x75", (340.0, 1020.0), (-332.0, 0.0), (340, 0, [50]), (83, 0, [25])),
    ("thick_thin_100", (250.0, 750.0), (-750.0, -250.0), (250, 250, [30, 12]),
     (250, 0, [30, 12])),
    ("parallel_100", (250.0, 750.0), (-300.0, 300.0), (250, 0, [65]), None),
    ("mixed_quadrants", (124.0, 620.0), (124.0, 620.0), (62, 0, [10]), (62, 0, [10])),
    ("mixed_quadrants", (250.0, 650.0), (-650.0, -250.0), (100, 0, [10]), (100, 0, [10])),
    ("mixed_quadrants", (-625.0, -250.0), (250.0, 625.0), (125, 0, [10]), (125, 0, [10])),
    ("parallel_quadrants_gvpb", (-750.0, -250.0), (250.0, 750.0), None, (250, 0, [65])),
    ("square_200_centre_mark", (300.0, 800.0), (-700.0, -200.0), (127, 0, [60, 37, 37]),
     (127, 0, [60, 37, 37])),
    ("ultrafine_square_2000", (100.0, 600.0), (-500.0, 0.0), (12.5, 0, [5]), (12.5, 0, [5])),
]  # fmt: skip


@pytest.mark.parametrize(("name", "xr", "yr", "bx", "by"), LATTICES)
@pytest.mark.parametrize("px", [0.5, 4.0])
def test_open_share_of_a_lattice_is_its_pitch_and_bars(
    name: str, xr: tuple, yr: tuple, bx: tuple | None, by: tuple | None, px: float
) -> None:
    w = _world(name)
    nx, ny = round((xr[1] - xr[0]) / px), round((yr[1] - yr[0]) / px)
    cx, cy = 0.5 * (xr[0] + xr[1]), 0.5 * (yr[0] + yr[1])
    g = Grid(nx, ny, px * UM, cx * UM, cy * UM)
    x0, x1 = cx - nx * px / 2, cx + nx * px / 2
    y0, y1 = cy - ny * px / 2, cy + ny * px / 2
    want = (1 - _bar_length(x0, x1, bx) / (x1 - x0)) * (1 - _bar_length(y0, y1, by) / (y1 - y0))
    mm = w.render(g)
    assert 1.0 - float(mm.opaque.mean(dtype=np.float64)) == pytest.approx(want, abs=1e-3)


def test_the_periodic_table_is_the_exact_sum_of_its_bars() -> None:
    """A lattice's coverage tabulated per view (pixels wider than its bars) against the
    exact sum of every bar's trapezoid at random pixel centres."""
    rng = np.random.default_rng(1)
    a, b = 40.0, 23.0  # a turned pixel's projection, wider than the bars
    for period, centres, widths in ((125.0, np.array([0.0, 62.5]), np.array([25.0, 12.0])),
                                    (2000.0, np.array([0.0]), np.array([30.0]))):  # fmt: skip
        u = rng.uniform(-5000.0, 5000.0, 4000)
        got = _grids._periodic(u, period, centres, widths, a, b)
        want = np.zeros(u.shape)
        for c, w in zip(centres, widths, strict=True):
            for m in range(-int(6000 / period) - 2, int(6000 / period) + 3):
                cc = c + m * period
                want += (_grids._trap_cdf(cc + w / 2 - u, a, b)
                         - _grids._trap_cdf(cc - w / 2 - u, a, b))  # fmt: skip
        assert np.abs(got - want).max() < 1e-4, period


def _honeycomb_open_um2(g: Grid, p: float, b: float) -> float:
    """The open area (um^2) of a honeycomb (centred, lattice along +x) inside a view: each
    hexagonal hole clipped to the view's square (an independent polygon computation)."""
    cols, rows = np.array([0, g.nx, g.nx, 0]), np.array([0, 0, g.ny, g.ny])
    x, y = g.pixel_to_world(cols, rows)
    win = np.stack([x, y], axis=1) / UM
    win = win if _glyphs._area(win) > 0 else win[::-1].copy()
    reach = float(np.abs(win).max()) + p
    rc = (p - b) / math.sqrt(3)
    th = math.pi / 6 + np.arange(6) * math.pi / 3
    k = math.ceil(reach / p) + 2
    total = 0.0
    for j in range(-k, k + 1):
        for i in range(-2 * k, 2 * k + 1):
            cx, cy = p * (i + j / 2), p * math.sqrt(3) / 2 * j
            if abs(cx) > reach or abs(cy) > reach:
                continue
            hexagon = np.stack([cx + rc * np.cos(th), cy + rc * np.sin(th)], axis=1)
            q = _glyphs._clip(hexagon, win)
            total += 0.0 if q is None else _glyphs._area(q)
    return total


@pytest.mark.parametrize(("name", "p", "b", "half"),
                         [("hex_100", 250, 35, 700.0), ("ultrafine_hex_1000", 25, 6, 300.0)])


@pytest.mark.parametrize(("px", "rot"), [(1.0, 0.0), (4.0, 0.3), (7.0, 1.0)])
def test_open_area_of_a_honeycomb_is_exact(
    name: str, p: float, b: float, half: float, px: float, rot: float
) -> None:
    """Hole polygons: the view's open area is the holes' area in it, at any pixel."""
    n = round(2 * half / px)
    g = Grid(n, n, px * UM, 0.0, 0.0, rot)
    mm = _world(name).render(g)
    got = float((1.0 - mm.opaque.astype(np.float64)).sum()) * px * px
    assert got == pytest.approx(_honeycomb_open_um2(g, p, b), rel=2e-3)


def test_a_whole_fine_honeycomb_is_drawn_hole_by_hole(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 1000-mesh honeycomb's whole field (~6300 holes) takes the exact hole path: the
    face-band fallback never runs for a whole-grid view."""
    w = _world("ultrafine_hex_1000")

    def no_fallback(*args: object) -> None:
        raise AssertionError("the face-band fallback ran")

    monkeypatch.setattr(_grids, "_hex_band_bars", no_fallback)
    for rot in (0.0, 0.3):
        w.render(Grid(512, 512, 3.3e-3 / 512, 0.0, 0.0, rot))


def test_a_fine_honeycomb_keeps_its_open_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past _HEX_MAX_HOLES the face bands (scaled to the share), below 3 pixel half-widths
    a pitch the share itself: a wide view holds the honeycomb's open share."""
    want = (19 / 25) ** 2
    w = _world("ultrafine_hex_1000")
    monkeypatch.setattr(_grids, "_HEX_MAX_HOLES", 10)
    for px, rot in ((2.0, 0.0), (5.0, 0.3), (20.0, 0.3)):
        n = round(1200 / px)
        mm = w.render(Grid(n, n, px * UM, 0.0, 0.0, rot))
        assert 1.0 - float(mm.opaque.mean(dtype=np.float64)) == pytest.approx(want, abs=4e-3)


def _whole_open(name: str, n: int = 512, **extra: object) -> tuple[MaterialMap, FilmsOnGrid]:
    w = _world(name, **extra)
    return w.render(Grid(n, n, 3.3e-3 / n)), w


@pytest.mark.parametrize(
    ("name", "area_um2", "count"),
    [
        ("slot_2x1", 1000.0 * 1000.0 + math.pi * 500.0**2, 1),
        ("triple_slot", 3 * 540.0 * 950.0, 3),
        ("diamond_slot", 1000.0 * 2000.0, 1),
        ("aperture_100", math.pi * 50.0**2, 1),
        ("pyrolytic_carbon", math.pi * 750.0**2, 1),
        ("selective_7", 7 * math.sqrt(3) / 2 * 434.0**2, 7),
        ("chien", 975.0**2 * (math.pi - math.acos(850 / 975)) + 850 * math.sqrt(975**2 - 850**2),
         1),
    ],
)
def test_openings_hold_their_area(name: str, area_um2: float, count: int) -> None:
    mm, _ = _whole_open(name)
    slots = [i for i in mm.instances if i.cls == "slot"]
    assert len(slots) == count
    assert _open_area_um2(mm) == pytest.approx(area_um2, rel=0.01)


def test_a_round_outline_is_exact_at_fine_pixels() -> None:
    """Arcs are chords within 0.02 px of the circle: a 100 um hole holds pi r^2 at 0.2 um
    pixels, and the disc's edge crosses a fine view where the radius puts it."""
    w = _world("aperture_100")
    g = Grid(600, 600, 0.2 * UM)
    mm = w.render(g)
    assert _open_area_um2(mm) == pytest.approx(math.pi * 50.0**2, rel=2e-4)
    # the outline's right edge at y = 0: the opaque profile steps at x = R
    g = Grid(200, 8, 0.5 * UM, 1525.0 * UM, 0.0)
    prof = w.render(g).opaque.astype(np.float64).mean(axis=0)
    x_edge = 1525.0 - 50.0 + 0.5 * float(prof.sum())  # um: opaque from the view's left side
    assert x_edge == pytest.approx(1525.0, abs=0.02)


def test_a_view_inside_an_opening_or_a_frame() -> None:
    """A view wholly inside a slot is open and in that slot's cell; one wholly inside a
    frame's metal is opaque; one inside a tab is opaque, outside the grid empty."""
    w = _world("slot_2x1", **BARE)
    mm = w.render(Grid(64, 64, 2 * UM, 100 * UM, 50 * UM))
    assert float(mm.opaque.max()) == 0.0
    slots = [i for i in mm.instances if i.cls == "slot"]
    assert len(slots) == 1 and float(slots[0].weights.min()) == pytest.approx(1.0)
    w = _world("serial_section_frame", **BARE)
    mm = w.render(Grid(64, 64, 2 * UM, 4800 * UM, 0.0))
    assert float(mm.opaque.min()) == pytest.approx(1.0)
    w = _world("tabbed_200", **BARE)
    a = math.radians(135.0)
    r = 1525.0 + 900.0
    mm = w.render(Grid(32, 32, 2 * UM, r * math.cos(a) * UM, r * math.sin(a) * UM))
    assert float(mm.opaque.min()) == pytest.approx(1.0)
    mm = w.render(Grid(32, 32, 2 * UM, 2500 * UM, 2500 * UM))
    assert float(mm.opaque.max()) == 0.0 and not _marks(mm, "orientation_mark")


def test_ring_slot_area_and_hole_arrays() -> None:
    mm, _ = _whole_open("ring_slot")
    ro, ri = 950.0, 800.0
    bridges = 2 * 125.0 * 150.0
    assert _open_area_um2(mm) == pytest.approx(math.pi * (ro**2 - ri**2) - bridges, rel=0.02)
    assert len([i for i in mm.instances if i.cls == "slot"]) == 2
    # round holes: counted from the template's numbers alone (a square lattice centred on a
    # hole, every hole wholly inside the field), the centre one larger
    mm, _ = _whole_open("round_holes_140")
    e = TABLE["round_holes_140"]
    p, r = e["hole_pitch_um"], e["hole_um"] / 2
    rc = e["centre_hole_um"] / 2
    field = 1525.0 - e["rim_um"]
    k = math.ceil(field / p)
    n = 0
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            rr = rc if i == j == 0 else r
            n += math.hypot(i * p, j * p) + rr <= field
    holes = [i for i in mm.instances if i.cls == "slot"]
    assert len(holes) == n > 150
    area = (n - 1) * math.pi * r**2 + math.pi * rc**2
    assert _open_area_um2(mm) == pytest.approx(area, rel=0.01)
    # the centre hole spills over its lattice cell's square: that cell holds the part inside
    centre = next(i for i in holes if i.attrs["ix"] == 0 and i.attrs["iy"] == 0)
    assert _weight_um2(mm, centre) > 2.2 * math.pi * r**2


def test_quadrant_dividers_part_the_regions() -> None:
    """The GVPB grid's quadrants are parted by solid bars along both axes."""
    w = _world("parallel_quadrants_gvpb", **BARE)
    d = TABLE["parallel_quadrants_gvpb"]["divider_um"]
    for x0, y0, nx, ny in ((-600.0, 0.0, 400, 4), (0.0, 600.0, 4, 400)):
        g = Grid(nx, ny, 1.0 * UM, x0 * UM, y0 * UM)
        mm = w.render(g)
        assert float(mm.opaque.min()) == pytest.approx(1.0)
    g = Grid(400, 4, 1.0 * UM, 0.0, 660.0 * UM)  # across the vertical divider, between bars
    prof = w.render(g).opaque.astype(np.float64).mean(axis=0)
    assert float(prof[150:250].sum()) == pytest.approx(d, abs=2.0)


def test_finder_counts_follow_the_template() -> None:
    # 100-mesh finder: the vendor's 60 squares, each with its binary pillars
    mm, _ = _whole_open("finder_100_star")
    assert len([i for i in mm.instances if i.cls == "square"]) == 60
    codes = sorted(int(i.attrs["label"].split()[-1]) for i in _marks(mm))
    assert codes == list(range(1, 61))
    # alpha-numeric index: A-O on top and bottom, 1-15 on both sides
    mm, _ = _whole_open("alphanumeric_15")
    texts = sorted(i.attrs["label"] for i in _marks(mm))
    assert len(texts) == 60
    assert texts.count("F4 col A") == 2 and texts.count("F4 row 15") == 2
    assert {i.attrs["text"] for i in _marks(mm) if "col" in i.attrs["label"]} == set("ABCDEFGHIJKLMNO")
    # the 9-grid: 23 blocks lettered as drawn (O, U and W skipped), the 24th blank
    mm, _ = _whole_open("finder_200_9grid")
    letters = [i.attrs["text"] for i in _marks(mm)]
    assert sorted(letters) == sorted("ABCDEFGHIJKLMNPQRSTVXYZ")
    # the Embra finder: twelve blocks, A-L
    mm, _ = _whole_open("embra_finder")
    assert sorted(i.attrs["text"] for i in _marks(mm)) == list("ABCDEFGHIJKL")
    # GVPB: the four quadrant numerals; Identigrid: its letter
    mm, _ = _whole_open("parallel_quadrants_gvpb")
    assert sorted(i.attrs["label"] for i in _marks(mm)) == [f"GVPB quadrant {k}" for k in "1234"]
    mm, _ = _whole_open("identigrid_b")
    assert [i.attrs["text"] for i in _marks(mm)] == ["B"]
    # the SEM finder: 5 x 5 squares, A-E and 1-5 round them
    mm, _ = _whole_open("sem_finder")
    assert len([i for i in mm.instances if i.cls == "square"]) == 25
    assert len(_marks(mm)) == 20
    # the 200-mesh index grids: 20 rows lettered A-T; 324 squares (the nearest symmetric
    # field to the vendor's 322) and the vendor's 332
    for name, n in (("finder_200_322", 324), ("gilder_hf3", 332)):
        mm, _ = _whole_open(name)
        assert len([i for i in mm.instances if i.cls == "square"]) == n
        rows = {i.attrs["text"] for i in _marks(mm) if " row " in i.attrs["label"]}
        assert rows == set("ABCDEFGHIJKLMNOPQRST")


def test_a_sequence_skips_the_letters_a_template_leaves_out() -> None:
    """Without its label table the 9-grid's blocks run A-Z in raster order, less
    ``label_skip``, then 1-99."""
    w = _world("finder_200_9grid", label_rows="", label_skip="OUW")
    texts = [w._carrier.glyphs.text[k] for k in range(w._carrier.glyphs.n)
             if w._carrier.glyphs.cls[k] == "finder_mark"]  # fmt: skip
    letters = [chr(65 + k) for k in range(26) if chr(65 + k) not in "OUW"]
    assert texts == letters + ["1"]


def test_no_open_film_cell_reaches_into_a_cut_in_the_outline() -> None:
    """The asbestos grid's notch reaches through its thin rim into the field: inside the
    notch there is neither metal nor an open films cell."""
    e = TABLE["asbestos_index"]
    R, h = 1525.0, e["rim_mark_um"]
    w = _world("asbestos_index", **BARE)
    g = Grid(200, 200, 1.0 * UM, 0.0, -(R - 0.5 * h) * UM)
    mm = w.render(g)
    j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
    x, y = (v / UM for v in g.pixel_to_world(j, i))
    depth = -y - (R - h)
    inside = (depth > 2.0) & (np.abs(x) < depth * math.tan(math.radians(30.0)) - 2.0)
    assert inside.sum() > 1000
    assert float(mm.opaque[inside].max()) < 1e-9
    cells = np.zeros(g.nx * g.ny)
    for c in mm.instances:
        if c.cls in ("square", "slot"):
            cells[c.pixels] += c.weights
    assert float(cells[inside.ravel()].max()) < 1e-9


#: The Maxtaform finder's block labels, row by row.
MAXTAFORM_ROWS = [
    "A B C D E", "F G H I J K L", "{osquare} M N O P Q R S {ring}",
    "{otriangle_down} T U V W X Y Z {odiamond}", "1 2 3 4 5 6", "7 8 9 10",
]


@pytest.mark.parametrize("name", ["maxtaform_finder", "london_h2"])
def test_block_labels_read_row_by_row_as_drawn(name: str) -> None:
    """Maxtaform (and the London H2, its 200-mesh twin): each row of blocks carries the
    image's labels, P above and W below the centre mark, none under the pointer."""
    w = _world(name)
    gl = w._carrier.glyphs
    marks = [(gl.Y[k], gl.X[k], gl.text[k]) for k in range(gl.n) if gl.cls[k] == "finder_mark"]
    rows: dict[float, list] = {}
    for y, x, t in marks:
        rows.setdefault(round(y * 1e6), []).append((x, t))
    got = [" ".join(t for _, t in sorted(v)) for _, v in sorted(rows.items(), reverse=True)]
    assert got == MAXTAFORM_ROWS
    code = TABLE[name]["code"]
    p = _mark_centre(w, f"{code} P")
    q = _mark_centre(w, f"{code} W")
    assert abs(p[0]) < 1e-9 and abs(q[0]) < 1e-9 and p[1] > 0 > q[1]
    tri = w._carrier.pointer_poly
    for _, x, t in marks:
        assert _grids._dist_to_poly(x, _mark_centre(w, f"{code} {t}")[1], tri) > 0


def test_labels_keep_clear_of_the_pointer_and_the_centre_mark() -> None:
    """Without its label table the Maxtaform finder labels its blocks in sequence, but none
    under the pointer; the HF15 grid's ring at the centre crossing gives way to the centre
    mark."""
    w = _world("maxtaform_finder", label_rows="")
    c = w._carrier
    gl = c.glyphs
    n = 0
    for k in range(gl.n):
        if gl.cls[k] == "finder_mark":
            n += 1
            rr = c._glyph_radius(gl.text[k], gl.h[k], gl.strokes[k])
            assert _grids._dist_to_poly(float(gl.X[k]), float(gl.Y[k]), c.pointer_poly) >= rr
    assert n == 42 - 2  # its 42 blocks, less the two under the pointer
    w = _world("london_hf15")
    gl = w._carrier.glyphs
    near = [k for k in range(gl.n) if gl.cls[k] == "finder_mark"
            and math.hypot(gl.X[k], gl.Y[k]) < 200 * UM]  # fmt: skip
    assert not near
    assert any(gl.text[k] == "{tring}" and math.hypot(gl.X[k], gl.Y[k]) < 400 * UM
               for k in range(gl.n))  # fmt: skip


def test_glyphs_a_few_pixels_tall_are_drawn_where_their_strokes_are() -> None:
    """A 24 um letter at 8 um a pixel (3 px tall) is drawn from its outline: a coarse view
    agrees with a fine one's block means pixel by pixel."""
    w = _world("finder_200_9grid", **BARE, glyph_um=24.0)
    x, y = _mark_centre(w, "F2 D")
    coarse = Grid(30, 30, 8.0 * UM, x, y)
    fine = Grid(150, 150, 1.6 * UM, x, y)
    a = w.render(coarse).opaque.astype(np.float64)
    b = _block_mean(w.render(fine).opaque.astype(np.float64), 5)
    assert np.abs(a - b).max() < 0.02


def test_london_h7_reads_l_m_above_and_p_q_below_its_centre() -> None:
    """The H7 inset: L and M either side of the centre bar above the star, P and Q below."""
    w = _world("london_h7")
    near = {}
    for k in range(w._carrier.glyphs.n):
        if w._carrier.glyphs.cls[k] == "finder_mark":
            x, y = w._carrier.glyphs.X[k], w._carrier.glyphs.Y[k]
            if math.hypot(x, y) < 400 * UM:
                near[w._carrier.glyphs.text[k]] = (x, y)
    assert set(near) == {"L", "M", "P", "Q"}
    assert near["L"][0] < 0 < near["M"][0] and near["L"][1] > 0 > near["P"][1]


@pytest.mark.parametrize("name", FINDERS)
def test_finder_labels_are_landmarks(name: str) -> None:
    """Every sequence label is unique (no wrap), every metal glyph stands in the open field
    and every cut one in metal, and no finder mark's label lies in the vacuum round the
    grid; squares carry their decoded coordinate."""
    w = _world(name, **BARE)
    c = w._carrier
    gl = c.glyphs
    # a rim index names a row or a column on both sides; every other label is one place
    seq = [(gl.attrs[k]["label"], gl.attrs[k].get("code_pos", 0)) for k in range(gl.n)
           if gl.cls[k] == "finder_mark" and not re.search(r" (row|col) ", gl.attrs[k]["label"])]
    seq += [(s.attrs["label"], 0) for s in c.shapes if s.cls == "finder_mark"]
    # (a code split per character, label_split: its characters share the code's label)
    assert len(seq) == len(set(seq))
    for k in range(gl.n):
        if gl.cls[k] != "finder_mark":
            continue
        x, y = float(gl.X[k]), float(gl.Y[k])
        if gl.layer[k] == "metal":
            assert c._in_field(x, y, 0.0), gl.text[k]
        elif gl.layer[k] == "cut" and TABLE[name].get("label_style") != "dot":
            assert c._on_metal(x, y, 0.0) and not (c.mask == "disc" and math.hypot(x, y) < c.r_in)
    if set(c.geom.modes()) - {"quadrants"}:
        mm = w.render(_whole(w, 256))
        assert any("finder" in i.attrs for i in mm.instances if i.cls == "square")


@pytest.mark.parametrize("name", FINDERS)
def test_no_finder_mark_is_labelled_outside_the_grid(name: str) -> None:
    w = _world(name, **BARE)
    g = _whole(w, 300)
    mm = w.render(g)
    R = w._carrier.R
    for m in _marks(mm):
        rows, cols = np.divmod(m.pixels, g.nx)
        x, y = g.pixel_to_world(cols + 0.5, rows + 0.5)
        assert float(np.hypot(x, y).max()) < R + g.pixel_m, m.attrs["label"]


def test_squares_carry_their_finder_coordinate() -> None:
    mm, _ = _whole_open("alphanumeric_15")
    sq = {(i.attrs["ix"], i.attrs["iy"]): i.attrs.get("finder") for i in mm.instances
          if i.cls == "square"}  # fmt: skip
    assert len(sq) == 225 and all(sq.values())
    assert len(set(sq.values())) == 225
    top_left = sq[min(k[0] for k in sq), max(k[1] for k in sq)]
    assert top_left == "F4 A1"
    mm, _ = _whole_open("maxtaform_finder")
    labels_ = {i.attrs.get("finder") for i in mm.instances if i.cls == "square"}
    assert "MF P" in labels_ and "MF W" in labels_


def test_finder_marks_say_which_square_they_mark() -> None:
    w = _world("gilder_hf3")
    mm = w.render(Grid(256, 256, 1.0 * UM, 300 * UM, -200 * UM))
    marks = [m for m in _marks(mm) if "cell_ix" in m.attrs and "cell_iy" in m.attrs]
    assert marks
    for m in marks:
        assert m.attrs["label"] == f"HF3 {m.attrs['text']}"
        x0, y0, x1, y1 = w.open_box(m.attrs["cell_ix"], m.attrs["cell_iy"])
        # the glyph's ink lies in its square (touching the bar above it)
        rows, cols = np.divmod(m.pixels, mm.grid.nx)
        x, y = mm.grid.pixel_to_world(cols + 0.5, rows + 0.5)
        assert np.all((x > x0 - 2 * UM) & (x < x1 + 2 * UM) & (y > y0 - 2 * UM) & (y < y1 + 6 * UM))


def test_index_labels_stand_where_the_template_puts_them() -> None:
    """Column letters a gap beyond the field's top bar; Embra's rows count up from the
    bottom (index_rows_up); a row label and a column label at a step stand side by side."""
    w = _world("alphanumeric_15")
    c = w._carrier
    e = TABLE["alphanumeric_15"]
    gh = e["glyph_um"] * UM
    x, y = _mark_centre(w, "F4 col C")
    k = next(k for k in range(c.glyphs.n) if c.glyphs.attrs[k].get("label") == "F4 col C")
    hh = c._half_ink("C", gh, c.glyphs.strokes[k])[1]
    top = 0.5 * 15 * e["pitch_y_um"] * UM  # the field's top bar's centre line
    assert y == pytest.approx(top + 0.5 * gh + hh, abs=0.01 * UM)  # gap: half a glyph
    assert x == pytest.approx((2 - 7) * e["pitch_um"] * UM, abs=0.01 * UM)  # column C
    w = _world("embra_coordinator")
    assert _mark_centre(w, "EC row 1")[1] < 0 < _mark_centre(w, "EC row 7")[1]
    w = _world("finder_200_322")
    gl = w._carrier.glyphs
    boxes = []
    for k in range(gl.n):
        if gl.cls[k] == "finder_mark" and (" row " in gl.attrs[k]["label"]
                                           or " col " in gl.attrs[k]["label"]):  # fmt: skip
            hw, hh = w._carrier._half_ink(gl.text[k], gl.h[k], gl.strokes[k])
            boxes.append((gl.X[k] - hw, gl.Y[k] - hh, gl.X[k] + hw, gl.Y[k] + hh))
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_rim_text_reads_upright_and_quadrant_numerals_turn_with_the_rim() -> None:
    w = _world("maxtaform_finder")
    gl = w._carrier.glyphs
    k = next(k for k in range(gl.n) if gl.text[k] == "F")
    assert gl.Y[k] < 0 and math.cos(gl.A[k]) == pytest.approx(1.0)  # below, read upright
    w = _world("parallel_quadrants_gvpb")
    gl = w._carrier.glyphs
    k = next(k for k in range(gl.n) if gl.text[k] == "3")
    assert gl.Y[k] < 0 and math.cos(gl.A[k]) < 0  # text_upright 0: tangent, top outward


def test_binary_pillars_read_least_significant_bit_on_the_right() -> None:
    """Decode a G150F1 square from the image: pillars long where its number's bits are 1,
    the least significant on the right (Ted Pella's G100F1 square 9)."""
    w = _world("gilder_f1_150", **BARE)
    c = w._carrier
    e = TABLE["gilder_f1_150"]
    mark = next(s for s in c.shapes if s.attrs.get("label") == "G150F1 9")
    i, j = mark.attrs["cell_ix"], mark.attrs["cell_iy"]
    x0, _y0, x1, y1 = c.open_box(i, j)
    px = 0.5 * UM
    probe = y1 - 0.5 * (e["pillar_short_um"] + e["pillar_long_um"]) * UM  # between lengths
    g = Grid(round((x1 - x0) / px), 2, px, 0.5 * (x0 + x1), probe)
    prof = w.render(g).opaque.astype(np.float64).mean(axis=0)
    runs = np.flatnonzero(np.diff((prof > 0.5).astype(int)) == 1)
    slots = (np.arange(e["code_bits"]) + 1) * (x1 - x0) / (e["code_bits"] + 1) / px
    bits = "".join("1" if np.any(np.abs(runs - s) < 0.8 * e["pillar_um"] / 0.5) else "0"
                   for s in slots)  # fmt: skip
    assert bits == mark.attrs["text"] == format(9, f"0{e['code_bits']}b")
    assert int(bits, 2) == 9


def test_orientation_marks_are_labelled() -> None:
    kinds = {}
    for name in ("square_100", "tabbed_200", "compustage_slot", "maxtaform_finder", "chien",
                 "asbestos_index", "thin_bar_200", "serial_section_frame", "folding_50",
                 "embra_finder", "london_h6"):  # fmt: skip
        w = _world(name)
        mm = w.render(_whole(w))
        kinds[name] = {i.attrs["kind"] for i in _marks(mm, "orientation_mark")}
    assert kinds["square_100"] == {"centre", "flag"}
    assert kinds["tabbed_200"] == {"tab"}
    assert kinds["compustage_slot"] == {"foot"}
    assert kinds["maxtaform_finder"] == {"centre", "pointer", "text"}
    assert kinds["chien"] == {"slit"}
    assert kinds["asbestos_index"] == {"notch"}
    assert kinds["thin_bar_200"] == {"lug"}
    assert kinds["serial_section_frame"] == {"chamfer"}
    assert kinds["folding_50"] == {"tab", "hinge"}
    assert kinds["embra_finder"] == {"chord", "round_notch"}
    assert kinds["london_h6"] == {"centre"}


def test_a_surface_mark_is_labelled_but_cannot_be_seen() -> None:
    """The dots are stamped, not cut: no material changes, so no contrast."""
    w = _world("synaptek_dot")
    dots = [s for s in w._carrier.shapes if s.attrs.get("kind") == "dot"]
    assert len(dots) == 2
    x0, y0, x1, y1 = dots[0].box
    g = Grid(96, 96, 4 * UM, 0.5 * (x0 + x1), 0.5 * (y0 + y1))
    optics = TemOptics(ht_v=300e3, acceptance_rad=5e-3, current_a=5e-9, exposure_s=0.5,
                       beam_radius_m=5e-3, lens_mode="LM")  # fmt: skip
    view = _render_view(w, g, "TEM", optics, CameraResponse(), np.random.default_rng(0))
    dot = [i for i in view.instances if i.attrs.get("kind") == "dot"]
    assert dot and dot[0].attrs["surface"] == 1
    assert dot[0].attrs[f"visible_{TEM_CHANNEL}"] in (0, -1)
    assert np.all(view.material.opaque == 1.0)


# ---------------------------------------------------------------------------------------------
# every mark changes the image by its ink
# ---------------------------------------------------------------------------------------------

#: (template, overrides that take the marks away, mark class, how the marks sit, view
#: centre um, field um): metal on open area adds its ink, a cut through solid rim takes it.
INK = [
    ("finder_200_9grid", {"finder": "none"}, "finder_mark", "metal", (0.0, 0.0), 1600.0,
     {"glyph_um": 80.0}),
    ("sem_finder", {"finder": "none"}, "finder_mark", "cut", (0.0, 0.0), 3050.0, {}),
    ("gilder_f1_150", {"rim_text": ""}, "orientation_mark", "cut", (0.0, 1400.0), 1200.0, {}),
    ("finder_100_star", {"rim_mark": "none"}, "orientation_mark", "cut", (0.0, 1375.0), 600.0,
     {}),
    ("parallel_quadrants_gvpb", {"rim_text": ""}, "orientation_mark", "cut", (0.0, 1395.0),
     900.0, {}),
]


def _ink_params() -> list[Any]:
    """INK at 0.5 and 3 um pixels, with the ids pytest gave them; a view over 1500 pixels
    across peaks above 3 GB (``bigmem``: measured on the Linux CI runner, 2026-10-17)."""
    out = []
    for px in (0.5, 3.0):
        for i, (name, plain, cls, how, c, fov, geom) in enumerate(INK):
            marks = [pytest.mark.bigmem] if fov / px > 1500 else []
            out.append(pytest.param(px, name, plain, cls, how, c, fov, geom, marks=marks,
                                    id=f"{px}-{name}-plain{i}-{cls}-{how}-c{i}-{fov}-geom{i}"))
    return out


@pytest.mark.parametrize(("px", "name", "plain", "cls", "how", "c", "fov", "geom"),
                         _ink_params())  # fmt: skip
def test_marks_change_the_image_by_their_ink(
    px: float, name: str, plain: dict, cls: str, how: str, c: tuple, fov: float, geom: dict
) -> None:
    w = _world(name, **BARE, **geom)
    g = Grid(round(fov / px), round(fov / px), px * UM, c[0] * UM, c[1] * UM)
    mm = w.render(g)
    without = _world(name, **BARE, **geom, **plain).render(g)
    marks = [m for m in _marks(mm, cls)]
    assert marks
    ink = sum(_weight_um2(mm, m) for m in marks)
    delta = _area_um2(mm, mm.opaque.astype(np.float64) - without.opaque.astype(np.float64))
    assert (delta if how == "metal" else -delta) == pytest.approx(ink, rel=5e-3)


@pytest.mark.parametrize("px", [0.5, 2.0])
def test_a_centre_mark_in_its_clearing_closes_its_ink(px: float) -> None:
    """The 200-mesh grid's "A" stands as metal in an opening cleared of bars: inside the
    clearing the image is opaque exactly where the letter's label is."""
    w = _world("square_200_centre_mark", **BARE)
    half = 0.45 * TABLE["square_200_centre_mark"]["centre_clear_um"]
    n = round(2 * half / px)
    g = Grid(n, n, px * UM)
    mm = w.render(g)
    mark = next(i for i in _marks(mm, "orientation_mark") if i.attrs["kind"] == "centre")
    assert _area_um2(mm, mm.opaque) == pytest.approx(_weight_um2(mm, mark), rel=2e-3)
    assert _weight_um2(mm, mark) > 0.05 * (2 * half) ** 2


@pytest.mark.bigmem
def test_binary_pillars_add_their_lengths_to_the_image() -> None:
    """A square's pillars add pillar width x their lengths (the quarter width each reaches
    into the bar it stands on is metal already)."""
    e = TABLE["finder_100_star"]
    w = _world("finder_100_star", **BARE)
    wo = _world("finder_100_star", **BARE, finder="none")
    want = sum(
        e["pillar_um"] * (e["pillar_long_um"] if bit == "1" else e["pillar_short_um"])
        for n in range(1, 61) for bit in format(n, f"0{e['code_bits']}b"))  # fmt: skip
    # exact at fine pixels; at 4 um (pillars 2.5 px wide) within the composition's bound
    for px, rel in ((0.5, 1e-6), (2.0, 1e-6), (4.0, 1e-2)):
        g = Grid(round(2600 / px), round(2600 / px), px * UM)
        a, b = w.render(g), wo.render(g)
        delta = _area_um2(a, a.opaque.astype(np.float64) - b.opaque.astype(np.float64))
        assert delta == pytest.approx(want, rel=rel), px


@pytest.mark.parametrize("name", FINDERS)
def test_a_whole_grid_keeps_its_metal_at_every_pixel(name: str) -> None:
    """Whole-grid opaque area at 4, 10 and 30 um a pixel within 0.5 % (marks under a
    pixel tall are squares of their ink, never lost)."""
    w = _world(name, **BARE)
    areas = []
    for px in (4.0, 10.0, 30.0):
        n = math.ceil(2.1 * w._carrier.r_out / (px * UM))
        mm = w.render(Grid(n, n, px * UM))
        areas.append(_area_um2(mm, mm.opaque))
    assert max(areas) / min(areas) - 1.0 < 5e-3, areas


# ---------------------------------------------------------------------------------------------
# glyphs
# ---------------------------------------------------------------------------------------------


def test_the_font_draws_letters_numerals_and_symbols() -> None:
    for c in [chr(65 + k) for k in range(26)] + [str(k) for k in range(10)]:
        assert c in _glyphs.CHARS
    assert _glyphs.check_text("H7 C4") is None
    assert "font" in str(_glyphs.check_text("h7"))
    assert _glyphs.tokens("A{star}1") == ["A", "{star}", "1"]
    # "0" is narrower than "O"
    assert _glyphs.glyph("0", 0.14).box[2] < _glyphs.glyph("O", 0.14).box[2] - 0.5


@pytest.mark.parametrize("char", ["A", "B", "R", "8", "4", "{star4}", "{mu}", "W", "{tring}",
                                  "{osquare}"])


@pytest.mark.parametrize("stencil", [False, True])
def test_a_glyph_is_the_exact_union_of_its_strokes(char: str, stencil: bool) -> None:
    """Point-sample the strokes' union (less the stencil bridges) on a fine lattice: the
    signed pieces' area is it."""
    g = _glyphs.glyph(char, 0.14, stencil)
    pieces = _glyphs._pieces(char, 1.4)
    x0, y0, x1, y1 = g.box
    n = 700
    xs = x0 + (np.arange(n) + 0.5) * (x1 - x0) / n
    ys = y0 + (np.arange(n) + 0.5) * (y1 - y0) / n
    X, Y = np.meshgrid(xs, ys)
    inside = np.zeros(X.shape, bool)
    for p in pieces:
        q = np.ones(X.shape, bool)
        for k in range(len(p)):
            ax, ay = p[k]
            bx, by = p[(k + 1) % len(p)]
            q &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) >= 0
        inside |= q
    if stencil:
        for bx0, by0, bx1, by1 in _glyphs._BRIDGES.get(char, ()):
            inside &= ~((X >= bx0) & (X <= bx1) & (Y >= by0) & (Y <= by1))
    sampled = inside.mean() * (x1 - x0) * (y1 - y0)
    assert g.area == pytest.approx(sampled, rel=0.01)
    # negative pieces are stored turned over (clockwise): their areas carry the sign
    signed = sum(_glyphs._area(p) for p in g.polys)
    assert signed == pytest.approx(g.area, rel=1e-9)


def test_stencil_bridges_leave_no_metal_island() -> None:
    """A cut glyph's counters are tied to the metal round it: flood the metal from outside
    the glyph's box on a fine raster of the stencil glyph; every metal sample is reached."""
    for char in ("A", "B", "D", "O", "P", "Q", "R", "0", "4", "6", "8", "9", "{logo}"):
        g = _glyphs.glyph(char, 0.14, True)
        x0, y0, x1, y1 = g.box
        n = 240
        xs = (x0 - 1) + (np.arange(n) + 0.5) * (x1 - x0 + 2) / n
        ys = (y0 - 1) + (np.arange(n) + 0.5) * (y1 - y0 + 2) / n
        X, Y = np.meshgrid(xs, ys)
        cover = np.zeros(X.shape)
        for p, sg in zip(g.polys, g.signs, strict=True):
            q = np.ones(X.shape, bool)
            pp = p if sg > 0 else p[::-1]
            for k in range(len(pp)):
                ax, ay = pp[k]
                bx, by = pp[(k + 1) % len(pp)]
                q &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) >= 0
            cover += sg * q
        metal = cover < 0.5
        reach = np.zeros_like(metal)
        reach[0, :] = metal[0, :]
        for _ in range(4 * n):  # 8-connected: a sliver where two strokes part is no island
            grown = reach.copy()
            grown[1:] |= reach[:-1]
            grown[:-1] |= reach[1:]
            grown[:, 1:] |= reach[:, :-1]
            grown[:, :-1] |= reach[:, 1:]
            grown[1:, 1:] |= reach[:-1, :-1]
            grown[:-1, :-1] |= reach[1:, 1:]
            grown[1:, :-1] |= reach[:-1, 1:]
            grown[:-1, 1:] |= reach[1:, :-1]
            grown &= metal
            if np.array_equal(grown, reach):
                break
            reach = grown
        assert np.array_equal(reach, metal), char


@pytest.mark.parametrize("px", [0.25, 1.0, 6.0, 40.0])
@pytest.mark.parametrize("rot", [0.0, 0.7])
def test_a_glyph_keeps_its_ink_area_at_any_pixel(px: float, rot: float) -> None:
    """A SEM-finder numeral (180 um, a stencil: its bridges out of its ink) and a G200HF3
    cell code (22 um: under a pixel at 40 um, drawn as squares of its characters' ink)
    from resolved to sub-pixel."""
    assert _glyphs.string_area("4", 0.14, True) < _glyphs.string_area("4", 0.14) - 1.0
    for name, label, stencil in (("sem_finder", "SEM row 4", True), ("gilder_hf3", "HF3 M3", False)):
        w = _world(name)
        gl = w._carrier.glyphs
        k = next(k for k in range(gl.n) if gl.attrs[k].get("label") == label)
        st = gl.strokes[k]
        want = (_glyphs.string_area(gl.text[k], st, stencil)
                * _glyphs.scale_for(gl.h[k], st) ** 2)  # fmt: skip
        n = max(8, round(400 / px))
        g = Grid(n, n, px * UM, gl.X[k] + 3 * UM, gl.Y[k] - 2 * UM, rot)
        mm = w.render(g)
        mark = next(i for i in _marks(mm) if i.attrs["label"] == label)
        got = float(mark.weights.sum(dtype=np.float64)) * (px * UM) ** 2
        assert got == pytest.approx(want, rel=2e-3), (name, px)


# ---------------------------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------------------------

#: The costliest templates of each kind (whole grids hold the most glyphs and edges).
COST = ("gilder_hf3", "finder_200_322", "pinpointer_400", "finder_200_9grid", "maxtaform_finder",
        "london_h7", "alphanumeric_15", "parallel_quadrants_gvpb", "polyslot", "round_holes_140",
        "ring_slot", "selective_7", "folding_50", "hex_100", "ultrafine_hex_1000",
        "ultrafine_square_2000", "serial_section_frame")  # fmt: skip


@pytest.mark.slow
def test_render_cost_at_512(monkeypatch: pytest.MonkeyPatch) -> None:
    """The carrier's own step per 512^2 view at 20 um, 200 um and 3.2 mm (and 10 mm for the
    serial-section frame), for the costliest template of each kind; reported, and bounded
    at 46 ms, about twice the slowest's ~23 ms at rest (a few ms typical, ~20 ms for a whole
    index grid's glyphs on a laptop), scaled by the machine's load (``_timing``); the
    30 ms budget is held on the reference machine at rest (at 1.3x the
    cost, it used 0.78 of itself at a load of 7)."""
    spent: list[float] = []
    orig = fog._Render._carrier
    clock = Clock()

    def timed(self: fog._Render) -> None:
        spent.append(clock.time(orig, self))

    monkeypatch.setattr(fog._Render, "_carrier", timed)
    report = {}
    for name in COST:
        w = _world(name, **BARE)
        fovs = [(20e-6, (130e-6, -70e-6)), (200e-6, (300e-6, 250e-6)), (3.2e-3, (0, 0))]
        if name == "serial_section_frame":
            fovs.append((11e-3, (0, 0)))
        for fov, c in fovs:
            g = Grid(512, 512, fov / 512, *c, rotation_rad=0.3)
            w.render(g)
            tc = []
            for _ in range(3):
                spent.clear()
                w.render(g)
                tc.append(spent[0])
            report[(name, fov)] = 1e3 * float(np.min(tc))
    print("carrier ms at 512^2:", {f"{n} {f * 1e6:g} um": round(v, 1) for (n, f), v in report.items()})
    clock.check(max(report.values()), 46.0, "catalogue carrier step, slowest", budget=30.0)
