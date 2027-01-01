"""The nanosheet class of the particles-on-film world: off at code defaults,
the spec and its relations, determinism, views that agree, matter at every level of detail,
drying over holes, labels and visibility, the phases, and cost."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest

from _timing import Clock
from _world_contract import check_map
from autoacem_scene import imaging, materials
from autoacem_scene.types import Grid, MaterialMap
from autoacem_scene.worlds import _sheets
from autoacem_scene.worlds import particles_on_film as pof
from autoacem_scene.worlds.particles_on_film import (
    ParticlesOnFilm,
    ParticlesOnFilmSpec,
    spec_key_problem,
)

#: Every class the world may emit with sheets on (its carrier included).
CLASSES = {
    "grid_bar", "square", "support_aC", "support_SiNx", "support_broken", "hole",
    "contamination", "particle", "aggregate", "agglomerate", "coffee_ring", "residue",
    "salt_crystal", "dust", "island", "burn_crater", "film_1L", "film_2L", "film_few",
    "flake_multi", "fold", "scroll", "curled_edge", "wrinkle",
}  # fmt: skip
#: A quiet continuous support with no particles: nothing but what a test adds.
QUIET = {
    "support": "continuous", "support_thickness_cv": 0.0, "support_mottle_cv": 0.0,
    "square_broken_fraction": 0.0, "contamination_per_square": 0.0, "drop_count": 0,
    "particle_coverage": 0.0, "island_per_100um2": 0.0, "salt_per_100um2": 0.0,
    "dust_per_mm2": 0.0, "residue_film_nm": 0.0, "residue_halo_fraction": 0.0,
    "square_empty_fraction": 0.0, "square_density_sigma": 0.0, "square_gradient": 0.0,
    "patch_sparse_fraction": 0.0, "bar_enrichment": 0.0,
}  # fmt: skip
#: Sheets of 2 um, every bending feature possible, a monolayer's rates for every layer count.
BENDY = {
    **QUIET, "sheet_coverage": 0.002, "sheet_material": "MoS2", "sheet_length_um": 2.0,
    "sheet_length_sigma": 0.1, "sheet_monolayer_fraction": 0.5, "sheet_bend_max_layers": 50,
    "sheet_bend_layer_exponent": 0.0,
}  # fmt: skip
#: A sheet rule with wrinkle children along its edge (the sheet pays for their film).
EDGE_WRINKLES = {"parent": "sheet", "child": "wrinkle", "placement": "along", "rate": 2.0,
                 "size_um": [0.2, 0.5], "height_nm": [5.0, 10.0]}  # fmt: skip
#: Every feature and relation at once (MXene with LiF, TiO2 and residue).
RICH = {
    "particle_coverage": 0.0, "residue_film_nm": 0.0, "sheet_coverage": 0.2,
    "sheet_material": "Ti3C2Tx", "sheet_length_um": 1.0, "sheet_fold_fraction": 0.4,
    "sheet_scroll_fraction": 0.2, "sheet_curl_fraction": 0.2, "sheet_wrinkle_per_um2": 1.0,
    "sheet_cluster_fraction": 0.2, "sheet_crumple_fraction": 0.1, "sheet_terrace_fraction": 0.3,
    "sheet_monolayer_fraction": 0.5, "sheet_full_scroll_fraction": 0.05,
    "sheet_overhang_crumple_fraction": 0.5, "sheet_chunk_fraction": 0.02,
    "sheet_associations.edge_crystal.rate": 0.3,
    "sheet_associations.edge_crystal.material": "LiF",
    "sheet_associations.sheet_halo.rate": 0.5, "sheet_associations.edge_particle.rate": 1.0,
    "sheet_associations.edge_residue.rate": 1.0, "sheet_associations.basal_particle.rate": 0.5,
}  # fmt: skip


def _open_centre(w: ParticlesOnFilm, near: tuple[float, float] = (0.0, 0.0)) -> tuple:
    i, j = w.cell_of(*near)
    x0, y0, x1, y1 = w.open_box(int(i[0]), int(j[0]))
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def _total(mm: MaterialMap, key: str) -> float:
    a = mm.amounts.get(key)
    return 0.0 if a is None else float(a.astype(np.float64).sum()) * mm.grid.pixel_m**2


def _draw_all(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every class drawn sheet by sheet at the most detail its size allows (no budget)."""
    monkeypatch.setattr(_sheets, "_COST_BUDGET", math.inf)
    monkeypatch.setattr(_sheets, "_SMALL_BUDGET", math.inf)


def _field_all(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every class left to the field."""
    monkeypatch.setattr(_sheets, "_COST_BUDGET", -1.0)
    monkeypatch.setattr(_sheets, "_SMALL_BUDGET", -1.0)
    monkeypatch.setattr(_sheets, "_ALWAYS_PX", math.inf)


def _view_of(w: ParticlesOnFilm, g: Grid, monkeypatch: pytest.MonkeyPatch
             ) -> tuple[MaterialMap, Any]:  # fmt: skip
    """A render and the sheets' view object (``_sheets._View``) that made it. The render is
    run by hand, as ``w.render`` runs it, so its state stays readable through ``v.r`` (a
    world's ``render`` releases it: ``_common._RenderBase.release``)."""
    seen: dict[str, Any] = {}
    orig = _sheets._View.run

    def spy(self: Any) -> Any:
        seen["v"] = self
        return orig(self)

    monkeypatch.setattr(_sheets._View, "run", spy)
    mm = pof._Render(w, g).run()
    monkeypatch.setattr(_sheets._View, "run", orig)
    return mm, seen["v"]


def _sheets_of(w: ParticlesOnFilm, g: Grid, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The table of sheets a view draws (``_View.sh``), by a spy on its deposit."""
    seen: dict[str, Any] = {}
    orig = _sheets._View._deposit

    def spy(self: Any) -> None:
        seen["sh"] = self.sh
        orig(self)

    monkeypatch.setattr(_sheets._View, "_deposit", spy)
    w.render(g)
    monkeypatch.setattr(_sheets._View, "_deposit", orig)
    return seen.get("sh", {})


# ---------------------------------------------------------------------------------------------
# off at code defaults
# ---------------------------------------------------------------------------------------------


def test_sheets_are_off_at_code_defaults() -> None:
    w = ParticlesOnFilm(3)
    assert w.spec.sheet_coverage == 0.0 and w.sheets is None
    assert w.phases() == ParticlesOnFilm(3, {}).phases()
    assert not set(w.phases()) & {"Ti3C2Tx", "GO", "LiF", "MoS2"}


@pytest.mark.parametrize("seed", [5, 23])
def test_any_sheet_field_changes_nothing_while_coverage_is_0(seed: int) -> None:
    """With sheet_coverage 0 no other sheet field (nor a relation) changes a byte."""
    knobs = {k: v for k, v in RICH.items() if k.startswith("sheet_") and k != "sheet_coverage"}
    g = Grid(160, 160, 0.25e-6, 20e-6, -10e-6, 0.3)
    a, b = (ParticlesOnFilm(seed, spec).render(g) for spec in ({}, knobs))
    assert sorted(a.amounts) == sorted(b.amounts) and len(a.instances) == len(b.instances)
    for key in a.amounts:
        np.testing.assert_array_equal(a.amounts[key], b.amounts[key])
    for i, j in zip(a.instances, b.instances, strict=True):
        assert (i.id, i.parent_id, i.cls) == (j.id, j.parent_id, j.cls)
        np.testing.assert_array_equal(i.weights, j.weights)


# ---------------------------------------------------------------------------------------------
# the spec and its relations
# ---------------------------------------------------------------------------------------------


def test_spec_round_trips_with_rules_and_dotted_keys() -> None:
    s = ParticlesOnFilmSpec.from_dict(RICH)
    d = s.to_dict()
    json.dumps(d)
    assert isinstance(d["sheet_associations"], dict)
    assert d["sheet_associations"]["edge_crystal"]["material"] == "LiF"
    assert ParticlesOnFilmSpec.from_dict(d) == s
    # a whole rule removed, one added, one replaced
    s2 = ParticlesOnFilmSpec.from_dict({
        "sheet_associations.wrinkle_branch": None,
        "sheet_associations.my_rule": {"parent": "sheet", "child": "residue",
                                       "placement": "around", "rate": 2.0,
                                       "size_um": [0.05, 0.1], "height_nm": [1.0, 2.0]},
        "sheet_associations.fold_end_wrinkle.rate": 3.0,
    })  # fmt: skip
    names = [r.name for r in s2.sheet_associations]
    assert "wrinkle_branch" not in names and "my_rule" in names
    assert next(r for r in s2.sheet_associations if r.name == "fold_end_wrinkle").rate == 3.0
    assert spec_key_problem("sheet_associations.edge_crystal.rate") is None
    assert spec_key_problem("sheet_associations.edge_crystal") is None
    assert spec_key_problem("sheet_associations.edge_crystal.colour") is not None
    assert spec_key_problem("sheets.edge_crystal.rate") is not None
    assert spec_key_problem("sheet_fold_fraction") is None


@pytest.mark.parametrize("bad", [
    {"sheet_material": "Au"}, {"sheet_material": "a-C"}, {"sheet_layer_model": "random"},
    {"sheet_coverage": -0.1}, {"sheet_monolayer_fraction": 1.5},
    {"sheet_multilayer_ratio": 1.0}, {"sheet_lw_ratio": (0.5, 2.0)},
    {"sheet_polygon_vertices": (2, 6)}, {"sheet_fold_flap_fraction": (0.1, 0.7)},
    {"sheet_folds_mean": 3.0}, {"sheet_scroll_turns": (0, 3)}, {"sheet_layers_max": 0},
    {"sheet_shape_polygon": 0.0, "sheet_shape_irregular": 0.0, "sheet_shape_disc": 0.0},
    {"sheet_association_generations": 9}, {"sheet_cluster_ring_enrichment": 0.5},
    {"sheet_associations.edge_crystal.material": "graphene"},
    {"sheet_associations.edge_crystal.size_um": None},
    {"sheet_associations.fold_end_wrinkle.parent": "sheet"},
    {"sheet_associations.fold_end_wrinkle.side": "outside_left"},
    {"sheet_associations.sheet_halo.height_nm": None},
    {"sheet_associations.edge_residue.material": "LiF"},
    {"sheet_associations.new": {"parent": "sheet", "child": "crystal"}},
])  # fmt: skip
def test_spec_rejects_bad_sheet_values(bad: dict) -> None:
    with pytest.raises((ValueError, TypeError)):
        ParticlesOnFilmSpec.from_dict(bad)


def test_new_phases_and_their_unit_layers() -> None:
    for key in ("Ti3C2Tx", "GO", "rGO", "NiFe_LDH", "MgAl_LDH", "gC3N4", "WS2"):
        assert materials.PHASES[key].unit == "layer" and key in materials.LAYER_NM
    assert materials.PHASES["LiF"].unit == "nm" and materials.LATTICE_D_NM["LiF"] > 0.0
    # densities (computed from composition and unit layer)
    for key, rho in (("Ti3C2Tx", 3.93), ("GO", 1.68), ("NiFe_LDH", 2.81), ("MgAl_LDH", 2.01),
                     ("gC3N4", 1.95), ("WS2", 7.71), ("MoS2", 5.00), ("graphene", 2.27)):
        assert materials.layer_density_g_cm3(key) == pytest.approx(rho, rel=0.01), key
    assert materials.layer_density_g_cm3("LiF") == pytest.approx(2.635, rel=1e-3)
    assert materials.areal_ug_cm2("graphene") == pytest.approx(0.0761, rel=0.01)


def test_a_layer_is_as_thick_as_the_films_world_counts_it() -> None:
    """A phase both the nanosheets and the films world count in layers has one unit layer
    (WS2: the measured 0.6178 nm)."""
    from autoacem_scene.worlds._common import _INTERLAYER_NM

    shared = set(materials.LAYER_NM) & set(_INTERLAYER_NM)
    assert {"graphene", "hBN", "MoS2", "WSe2", "WS2"} <= shared
    assert {k: materials.LAYER_NM[k] for k in shared} == {k: _INTERLAYER_NM[k] for k in shared}


# ---------------------------------------------------------------------------------------------
# the world's contract, determinism, views
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("fov", "rot", "mirror"), [(4e-6, 0.3, False), (40e-6, 1.1, True),
                                                    (400e-6, 2.0, False), (3e-3, 0.5, True)])
def test_render_meets_the_contract(fov: float, rot: float, mirror: bool) -> None:
    w = ParticlesOnFilm(4, RICH)
    c = _open_centre(w) if fov < 1e-3 else (0.0, 0.0)
    mm = w.render(Grid(256, 256, fov / 256, *c, rot, mirror))
    check_map(mm, w.phases(), CLASSES, signed={"fold"})
    assert "Ti3C2Tx" in mm.amounts


def test_render_is_deterministic_and_seeded() -> None:
    w = ParticlesOnFilm(9, RICH)
    g = Grid(256, 256, 30e-9, *_open_centre(w), 0.4)
    a, b = w.render(g), ParticlesOnFilm(9, RICH).render(g)
    assert set(a.amounts) == set(b.amounts)
    for k in a.amounts:
        np.testing.assert_array_equal(a.amounts[k], b.amounts[k])
    assert [i.id for i in a.instances] == [i.id for i in b.instances]
    c = ParticlesOnFilm(10, RICH).render(g)
    other = c.amounts.get("Ti3C2Tx", np.zeros_like(a.amounts["Ti3C2Tx"]))
    assert not np.array_equal(a.amounts["Ti3C2Tx"], other)


def _same_lattice(w: ParticlesOnFilm, keys: tuple[str, ...], big_n: int, p: float, rot: float,
                  mirror: bool, n: int = 96, tiles: int = 4, margin: int = 0) -> float:
    """The largest difference (relative to the large view's maximum) between small views
    and the same pixels of a large view on one pixel lattice, ``margin`` pixels in from the
    small views' edges."""
    cx, cy = _open_centre(w)
    big = Grid(big_n, big_n, p, cx, cy, rot, mirror)
    mb = w.render(big)
    worst = 0.0
    for k in range(tiles):
        oj, oi = 31 + (big_n - n - 62) * k // max(tiles - 1, 1), big_n - n - 29 - 97 * k
        sx, sy = big.pixel_to_world(oj + n / 2, oi + n / 2)
        ms = w.render(Grid(n, n, p, float(sx), float(sy), rot, mirror))
        for key in keys:
            a = ms.amounts.get(key, np.zeros((n, n))).astype(np.float64)
            full = mb.amounts.get(key, np.zeros((big_n, big_n))).astype(np.float64)
            b = full[oi:oi + n, oj:oj + n]
            d = np.abs(a - b)[margin:n - margin, margin:n - margin]
            worst = max(worst, float(d.max()) / max(float(full.max()), 1e-30))
    return worst


@pytest.mark.parametrize(("p", "rot", "mirror"), [(10e-9, 0.0, False), (25e-9, 0.7, True),
                                                  (300e-9, 1.1, True)])
def test_overlapping_turned_and_mirrored_views_agree(
    p: float, rot: float, mirror: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small views and the same pixels of a large view (turned, mirrored) hold the same
    sheets, residue, crystals and grains, drawn one by one: every draw is the world's,
    every decision the pixel size's (boxes, outlines or features). Every class is drawn
    unit by unit here (the field has a test of its own); a view's outer 8 px are left out
    (the children of sheets beyond its edge)."""
    _draw_all(monkeypatch)
    # residue over the openings kept whole: the share that stays there is the carrier's
    # map (its holes' rendering at a view's edge), not the sheets'
    spec = {**RICH, "support": "holey", "holes": "regular", "residue_hole_span": 1.0}
    w = ParticlesOnFilm(11, spec)
    assert _same_lattice(w, ("Ti3C2Tx", "hydrocarbon", "LiF", "TiO2"), 640, p, rot, mirror,
                         margin=8) < 1e-6  # fmt: skip


@pytest.mark.parametrize(("p", "rot", "mirror"), [(80e-9, 0.4, False), (300e-9, 1.1, True)])
def test_overlapping_views_agree_where_the_field_draws(
    p: float, rot: float, mirror: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Classes left to the field (here every class) are a Poisson count per pixel from the
    world's hash of the pixel's place, of a mean the world's maps set: overlapping views on
    one pixel lattice hold the same count in every pixel away from their edges; the amounts
    differ by the world's maps (the carrier's float32 support, the patch map's nodes
    anchored at a view's corner: a percent or two), the totals by less."""
    _field_all(monkeypatch)
    spec = {**RICH, "support": "holey", "holes": "regular", "residue_hole_span": 1.0}
    w = ParticlesOnFilm(11, spec)
    cx, cy = _open_centre(w)
    big_n, n, m = 640, 160, 12
    big = Grid(big_n, big_n, p, cx, cy, rot, mirror)
    full = w.render(big).amounts["Ti3C2Tx"].astype(np.float64)
    for oj, oi in ((40, 400), (300, 120), (430, 430)):
        sx, sy = big.pixel_to_world(oj + n / 2, oi + n / 2)
        a = w.render(Grid(n, n, p, float(sx), float(sy), rot, mirror)).amounts["Ti3C2Tx"]
        a = a.astype(np.float64)[m:n - m, m:n - m]
        b = full[oi + m:oi + n - m, oj + m:oj + n - m]
        assert b.sum() > 0.0
        assert a.sum() == pytest.approx(b.sum(), rel=0.01)
        # the same counts in every pixel: a count one off would differ by a sheet's matter
        hit = (a > 0.0) | (b > 0.0)
        assert np.all(np.abs(a - b)[hit] < 0.05 * np.maximum(a, b)[hit])


# ---------------------------------------------------------------------------------------------
# matter at every level of detail
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("feature", [
    {"sheet_fold_fraction": 1.0, "sheet_folds_mean": 2.0},
    {"sheet_scroll_fraction": 1.0}, {"sheet_curl_fraction": 1.0},
    {"sheet_wrinkle_per_um2": 3.0, "sheet_fold_fraction": 0.5},
    {"sheet_crumple_fraction": 1.0},
    {"sheet_terrace_fraction": 1.0, "sheet_monolayer_fraction": 0.0},
    {"sheet_full_scroll_fraction": 1.0},
    {"sheet_cluster_fraction": 1.0, "sheet_fold_fraction": 0.5, "sheet_wrinkle_per_um2": 2.0},
    {"sheet_crumple_fraction": 1.0, "sheet_associations.edge_wr": EDGE_WRINKLES},
    {"sheet_full_scroll_fraction": 1.0, "sheet_associations.edge_wr": EDGE_WRINKLES},
    {"sheet_fold_fraction": 0.5, "sheet_associations.over_wr": {**EDGE_WRINKLES,
                                                               "placement": "over"}},
])  # fmt: skip


@pytest.mark.bigmem
def test_features_hold_the_sheets_matter_at_every_pixel_size(
    feature: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Folds mirror area, scrolls and curls retract the edge by the film they hold, wrinkles
    shrink the sheet, crumpling moves projected area into ridges: a view holding its sheets
    whole holds the same layers whether they are boxes, outlines or drawn with features."""
    w = ParticlesOnFilm(7, {**BENDY, **feature})
    found = None
    for seed_c in range(40):
        rng = np.random.default_rng(seed_c)
        c = np.array(_open_centre(w)) + rng.uniform(-15e-6, 15e-6, 2)
        g = Grid(600, 600, 60e-6 / 600, *c)
        sh = _sheets_of(w, g, monkeypatch)
        if not sh or sh["x"].size == 0:
            continue
        reach = (sh["rb"] * math.sqrt(2.0) + 0.5e-6)
        inside = ((np.abs(sh["x"] - c[0]) + reach < 30e-6) & (np.abs(sh["y"] - c[1]) + reach
                                                                < 30e-6))  # fmt: skip
        outside = ((np.abs(sh["x"] - c[0]) - reach > 30e-6) | (np.abs(sh["y"] - c[1]) - reach
                                                                > 30e-6))  # fmt: skip
        if np.all(inside | outside) and np.any(inside):
            found = c
            break
    assert found is not None
    tots = []
    for p in (8e-9, 25e-9, 80e-9, 300e-9, 1e-6):
        n = round(60e-6 / p)
        tots.append(_total(w.render(Grid(n, n, 60e-6 / n, *found)), "MoS2"))
    assert tots[0] > 0.0
    for t in tots[1:]:
        assert t == pytest.approx(tots[0], rel=1e-6, abs=0.0)


def _inner_view(w: ParticlesOnFilm, n: int = 512) -> Grid:
    """A view within one square (80 % of its side): the deposit's factor is the square's."""
    c = _open_centre(w)
    i, j = w.cell_of(*c)
    x0, y0, x1, y1 = w.open_box(int(i[0]), int(j[0]))
    side = 0.8 * min(x1 - x0, y1 - y0)
    return Grid(n, n, side / n, *c)


@pytest.mark.parametrize("rule", ["", "sheet_halo", "edge_residue"])
def test_the_field_holds_the_sheets_matter_in_expectation(rule: str,
                                                          monkeypatch: pytest.MonkeyPatch
                                                          ) -> None:  # fmt: skip
    """Classes left to the field hold, over a view of ten thousand sheets on a quiet film,
    the matter their classes' means and rates say (a percent or two: a Poisson count per
    pixel), and the matter the same sheets drawn one by one hold, and the residue their
    rules bring (within the classes' means, which are drawn once per world from a few
    hundred sheets each: a few percent); the field is labelled by crowd instances, one per
    layer class."""
    spec = {**QUIET, "sheet_coverage": 0.2, "sheet_material": "GO", "sheet_length_um": 0.3,
            "sheet_length_sigma": 0.2, "sheet_monolayer_fraction": 1.0,
            "sheet_cluster_fraction": 0.3, "sheet_cluster_sheets_median": 3.0,
            "sheet_cluster_sheets_sigma": 0.2}  # fmt: skip
    if rule:
        spec[f"sheet_associations.{rule}.rate"] = 0.6 if rule == "sheet_halo" else 2.0
    w = ParticlesOnFilm(2, spec)
    g = _inner_view(w)
    m = w.sheets
    area = g.fov_x_m * g.fov_y_m
    _draw_all(monkeypatch)
    drawn = w.render(g)
    _field_all(monkeypatch)
    field = w.render(g)
    if not rule:
        want = area * sum(rate * float(np.sum(tab.p * tab.mass))
                          for rate, tab in ((m.rate_single, m.single),
                                            (m.rate_cluster, m.cluster)))  # fmt: skip
        assert _total(field, "GO") == pytest.approx(want, rel=0.03)
        assert _total(field, "GO") == pytest.approx(_total(drawn, "GO"), rel=0.1)
        crowd = [i for i in field.instances if i.attrs.get("crowd")]
        assert crowd and all(i.attrs["kind"] == "sheet_crowd" for i in crowd)
        assert len({i.cls for i in crowd}) == len(crowd)
        return
    want = area * sum(rate * float(np.sum(tab.p * np.array([kd.get("hydro", 0.0) for kd in kids])))
                      * n_mem for rate, tab, kids, n_mem in (
                          (m.rate_single, m.single, m.kids, 1.0),
                          (m.rate_cluster, m.cluster, m.kids_m, m.mean_n)))  # fmt: skip
    hydro_f, hydro_d = _total(field, "hydrocarbon"), _total(drawn, "hydrocarbon")
    assert hydro_f == pytest.approx(want, rel=0.03)
    assert hydro_f == pytest.approx(hydro_d, rel=0.1)


def test_overlapping_views_agree_on_the_field_pixel_for_pixel(monkeypatch: pytest.MonkeyPatch
                                                              ) -> None:  # fmt: skip
    """With no texture in the world but a drop's (a quiet film), overlapping turned views
    hold the field's matter pixel for pixel: the drop's coarse nodes lie on the views'
    common pixel lattice, and every pixel's count is the world's draw at its place (a dense
    field, so a count changes wherever the mean it is drawn from does)."""
    _field_all(monkeypatch)
    spec = {**QUIET, "drop_count": 1, "drop_radius_um": (300.0, 300.0), "drop_offset_um": 0.0,
            "coffee_ring_width_um": (15.0, 15.0), "sheet_coverage": 1.0,
            "sheet_material": "MoS2", "sheet_length_um": 0.1}  # fmt: skip
    w = ParticlesOnFilm(3, spec)
    # on the coffee ring, where the drop's level curves most between the coarse nodes
    cx, cy = _open_centre(w, (w.drop_x[0] + w.drop_r[0], w.drop_y[0]))
    cx = float(w.drop_x[0] + w.drop_r[0])
    p, big_n, n, rot = 200e-9, 384, 128, 0.45
    big = Grid(big_n, big_n, p, cx, cy, rot)
    full = w.render(big).amounts["MoS2"].astype(np.float64)
    for oj, oi in ((32, 200), (220, 90)):
        sx, sy = big.pixel_to_world(oj + n / 2, oi + n / 2)
        a = w.render(Grid(n, n, p, float(sx), float(sy), rot)).amounts["MoS2"]
        m = 8
        a = a.astype(np.float64)[m:n - m, m:n - m]
        b = full[oi + m:oi + n - m, oj + m:oj + n - m]
        assert b.sum() > 0.0
        assert np.abs(a - b).max() <= 1e-5 * full.max()


def test_a_turned_view_gives_each_pixel_its_own_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """The field's per-pixel draw is keyed by the pixel's index on the view's own lattice:
    no two pixels of a turned or mirrored view share a key."""
    w = ParticlesOnFilm(3, {**QUIET, "sheet_coverage": 0.05})
    for rot, mirror in ((0.3, False), (math.pi / 4, True), (1.1, False)):
        g = Grid(200, 160, 50e-9, 1e-6, 2e-6, rot, mirror)
        _, v = _view_of(w, g, monkeypatch)
        j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
        x, y = g.pixel_to_world(j.ravel(), i.ravel())
        ix, iy, _ = v.r._lattice_index(np.asarray(x), np.asarray(y))
        assert np.unique(ix * 10**6 + iy).size == g.nx * g.ny


def test_coverage_is_the_sheets_projected_area() -> None:
    """On a quiet continuous film, sheet_coverage is the sheets' area per area (overlaps
    counted twice): the mean layers over a wide view over the mean layers per sheet."""
    spec = {**QUIET, "sheet_coverage": 0.05, "sheet_material": "graphene",
            "sheet_layer_model": "delaminated", "sheet_monolayer_fraction": 1.0,
            "sheet_length_um": 1.0}  # fmt: skip
    w = ParticlesOnFilm(5, spec)
    g = Grid(512, 512, 120e-9, *_open_centre(w))
    mean = _total(w.render(g), "graphene") / g.fov_x_m**2
    assert mean == pytest.approx(0.05, rel=0.25)


# ---------------------------------------------------------------------------------------------
# drying over holes, stiffness, relations
# ---------------------------------------------------------------------------------------------


def test_sheets_bridge_or_fall_through_openings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Over regular holes larger than the sheets: with no bridging every sheet that lands
    wholly within one is lost; with full bridging it rests across the rim instead, so more
    sheets stay, and those that stay over a hole reach its rim."""
    base = {**QUIET, "support": "holey", "holes": "regular", "hole_diameter_um": 4.0,
            "hole_pitch_um": 6.0, "sheet_coverage": 0.05, "sheet_material": "MoS2",
            "sheet_length_um": 0.6, "sheet_length_sigma": 0.2}  # fmt: skip
    counts = []
    for bridge in (0.0, 1.0):
        w = ParticlesOnFilm(3, {**base, "sheet_bridge_fraction": bridge})
        g = Grid(512, 512, 60e-9, *_open_centre(w))
        sh = _sheets_of(w, g, monkeypatch)
        counts.append(sh["x"].size)
        sup = w.support_at(sh["unit_x"], sh["unit_y"], np.sqrt(sh["a"] / math.pi), signed=False)
        reach = np.sqrt(sh["a"] / math.pi)
        # nothing rests wholly inside an opening
        assert np.all(sup["on"] | (sup["depth"] <= reach * (1 + 1e-9) + 1e-12))
    assert counts[1] > counts[0]


def test_stiff_sheets_never_bend() -> None:
    spec = {**BENDY, "sheet_layer_model": "platelet", "sheet_thickness_nm": (20.0, 30.0),
            "sheet_bend_max_layers": 10, "sheet_bend_layer_exponent": 0.0,
            "sheet_fold_fraction": 1.0, "sheet_scroll_fraction": 1.0,
            "sheet_wrinkle_per_um2": 5.0, "sheet_crumple_fraction": 1.0,
            "sheet_coverage": 0.05}  # fmt: skip
    w = ParticlesOnFilm(1, spec)
    mm = w.render(Grid(400, 400, 25e-9, *_open_centre(w)))
    cls = {i.cls for i in mm.instances}
    assert "flake_multi" in cls
    assert not cls & {"fold", "scroll", "curled_edge", "wrinkle"}


def test_folds_bring_wrinkles_by_their_rules_and_rates() -> None:
    spec = {**BENDY, "sheet_coverage": 0.05, "sheet_fold_fraction": 1.0,
            "sheet_associations.fold_side_wrinkle.rate": 5.0,
            "sheet_associations.fold_end_wrinkle.rate": 5.0}  # fmt: skip
    w = ParticlesOnFilm(2, spec)
    g = Grid(512, 512, 20e-9, *_open_centre(w))
    kids = [i for i in w.render(g).instances if i.attrs.get("assoc_rule")]
    rules = {i.attrs["assoc_rule"] for i in kids}
    assert {"fold_side_wrinkle", "fold_end_wrinkle"} <= rules
    assert all(i.cls == "wrinkle" and i.attrs["assoc_parent_kind"] in ("fold", "wrinkle")
               for i in kids)  # fmt: skip
    off = {**spec, "sheet_association_scale": 0.0}
    assert not [i for i in ParticlesOnFilm(2, off).render(g).instances
                if i.attrs.get("assoc_rule")]  # fmt: skip


def test_sheets_bring_residue_crystals_and_grains() -> None:
    spec = {**QUIET, "sheet_coverage": 0.1, "sheet_material": "Ti3C2Tx",
            "sheet_length_um": 1.5, **{k: v for k, v in RICH.items()
                                       if k.startswith("sheet_associations")}}  # fmt: skip
    w = ParticlesOnFilm(6, spec)
    assert {"LiF", "TiO2", "hydrocarbon"} <= set(w.phases())
    mm = w.render(Grid(512, 512, 15e-9, *_open_centre(w)))
    check_map(mm, w.phases(), CLASSES, signed={"fold"})
    assert {"LiF", "TiO2", "hydrocarbon"} <= set(mm.amounts)
    by = {}
    for i in mm.instances:
        by.setdefault(i.cls, []).append(i)
    assert any(i.attrs.get("material") == "LiF" for i in by.get("salt_crystal", []))
    assert any(i.attrs.get("material") == "TiO2" for i in by.get("particle", []))
    assert {i.attrs.get("kind") for i in by.get("residue", [])} & {"sheet_halo", "sheet_patch"}
    sheets = [i for i in mm.instances if i.attrs.get("kind") == "nanosheet"]
    assert any(i.attrs["edge_particles"] > 0 for i in sheets)
    assert any(i.attrs["residue_nm"] > 0 for i in sheets)
    # off: no crystals, grains or residue
    w0 = ParticlesOnFilm(6, {k: v for k, v in spec.items() if not k.startswith("sheet_assoc")})
    assert not {"LiF", "TiO2"} & set(w0.phases())


# ---------------------------------------------------------------------------------------------
# labels and visibility
# ---------------------------------------------------------------------------------------------


def test_sheets_are_labelled_by_their_layers_with_their_attributes() -> None:
    w = ParticlesOnFilm(4, RICH)
    mm = w.render(Grid(512, 512, 30e-9, *_open_centre(w)))
    sheets = [i for i in mm.instances if i.attrs.get("kind") in ("nanosheet", "chunk")]
    assert sheets
    want = {"material", "layers", "thickness_nm", "lateral_um", "width_um", "shape",
            "over_hole", "overhang_fraction", "isolated", "folded", "n_folds",
            "scrolled_edge_um", "curled_edge_um", "wrinkles", "crumpled", "terraced",
            "residue_nm", "edge_particles", "roi_thin_over_hole", "clean_edge"}  # fmt: skip
    for i in sheets:
        assert want <= set(i.attrs), sorted(want - set(i.attrs))
        n = i.attrs["layers"]
        assert i.cls == ("flake_multi" if i.attrs["kind"] == "chunk"
                         else {1: "film_1L", 2: "film_2L"}.get(n, "film_few" if n <= 5
                                                               else "flake_multi"))  # fmt: skip
        assert i.own and set(i.own) == {"Ti3C2Tx"}
    ids = {i.id: i for i in mm.instances}
    for i in mm.instances:
        if i.attrs.get("kind") in ("sheet_fold", "sheet_edge", "sheet_wrinkle"):
            parent = ids.get(i.parent_id)
            assert parent is not None and parent.attrs.get("kind") in ("nanosheet", "restack")
    clusters = [i for i in mm.instances if i.attrs.get("kind") == "restack"]
    assert clusters and all(i.cls == "flake_multi" and i.attrs["n_sheets"] >= 2
                            for i in clusters)  # fmt: skip
    for i in clusters:  # the most layers a pixel holds, from its own material
        most = float(np.max(i.own["Ti3C2Tx"] / np.maximum(i.weights, 1e-6)))
        assert i.attrs["layers_max"] == _sheets._whole_layers(most) >= 1


def test_a_restacks_most_layers_is_whole_where_the_sheets_are() -> None:
    """``layers_max`` is the ceiling of amount over cover, a whole number in exact arithmetic
    where whole sheets overlap: a rounding just above it is that number
    (two platforms' roundings made one restack 6 or 7 layers)."""
    assert _sheets._whole_layers(6.0) == 6
    assert _sheets._whole_layers(math.nextafter(6.0, 7.0)) == 6
    assert _sheets._whole_layers(6.000000000000002) == 6
    assert _sheets._whole_layers(math.nextafter(6.0, 5.0)) == 6
    assert _sheets._whole_layers(6.2) == 7 and _sheets._whole_layers(0.3) == 1


def test_burns_take_the_sheets_labels_with_their_layers(monkeypatch: pytest.MonkeyPatch
                                                        ) -> None:  # fmt: skip
    """With burns and sheets both on, a crater takes the sheets' layers and, with them, their
    labels: the contract holds (own within the map), and the
    sheets' labels keep nothing of the cores a burn emptied. The heat-affected zone leaves
    the sheets whole, their layers and labels (assumed)."""
    from autoacem_scene.worlds import _burns

    seen: dict[str, Any] = {}
    real = _burns.apply_to_films

    def spy(instances: list, burns: Any) -> None:
        seen["burns"] = burns
        real(instances, burns)

    monkeypatch.setattr(_burns, "apply_to_films", spy)
    spec = {**QUIET, "sheet_coverage": 0.5, "sheet_material": "MoS2", "sheet_length_um": 1.0,
            "sheet_cluster_fraction": 0.2, "burn_series_per_square": 20.0,
            "burn_per_series": (5.0, 10.0), "burn_diameter_um": (3.0, 8.0),
            "burn_support_loss_fraction": 1.0, "burn_rim_raised_fraction": 0.5,
            "burn_min_bar_um": 5.0}  # fmt: skip
    films = {"film_1L", "film_2L", "film_few", "flake_multi", "fold", "scroll", "curled_edge",
             "wrinkle"}  # fmt: skip
    had = left = in_zone = 0.0
    for seed in range(3):
        w = ParticlesOnFilm(seed, spec)
        g = Grid(256, 256, 0.25e-6, *_open_centre(w))
        mm = w.render(g)
        check_map(mm, w.phases(), CLASSES, signed={"burn_crater"})
        # (a crater's weights are rim - core, signed by its rim: a thinned rim's are negative)
        core = np.concatenate([c.pixels[c.weights < -0.999] for c in mm.instances
                               if c.cls == "burn_crater" and c.attrs["rim_excess"] > 0.0]
                              + [np.zeros(0, np.int64)])  # fmt: skip
        assert core.size > 20
        assert np.abs(mm.amounts["MoS2"].ravel()[core]).max() < 1e-3
        in_core = np.zeros(g.nx * g.ny, dtype=bool)
        in_core[core] = True
        plain = ParticlesOnFilm(seed, {**spec, "burn_series_per_square": 0.0}).render(g)
        had += sum(float(i.weights[in_core[i.pixels]].sum()) for i in plain.instances
                   if i.cls in films)  # fmt: skip
        left += sum(float(i.weights[in_core[i.pixels]].sum()) for i in mm.instances
                    if i.cls in films)  # fmt: skip
        # the heat-affected zone alone (the deposit's cover drops, its matter stays)
        b = seen["burns"]
        zone = (b.f_dep == 1.0) & (b.f_cov < 1.0)
        assert zone.sum() > 100
        np.testing.assert_array_equal(mm.amounts["MoS2"].ravel()[zone],
                                      plain.amounts["MoS2"].ravel()[zone])
        for got in ((i.id, i.weights[zone[i.pixels]].sum()) for i in mm.instances
                    if i.cls in films):  # fmt: skip
            was = next(i for i in plain.instances if i.id == got[0])
            assert got[1] == pytest.approx(float(was.weights[zone[was.pixels]].sum()), abs=1e-6)
            in_zone += float(got[1])
    assert had > 10.0 and left < 1e-3 * had
    assert in_zone > 10.0


def test_sheet_instances_carry_their_own_contrast() -> None:
    w = ParticlesOnFilm(4, {**QUIET, "sheet_coverage": 0.1, "sheet_material": "MoS2",
                            "sheet_length_um": 1.0})  # fmt: skip
    g = Grid(128, 128, 40e-9, *_open_centre(w))
    mm = w.render(g)
    from autoacem_scene.types import TemOptics

    optics = TemOptics(200e3, 5e-3, 1e-9, 1.0, 1.0)
    own = imaging.instance_contrast(mm, optics, mm.instances, phases=w.phases())
    sheets = [i for i in mm.instances if i.attrs.get("kind") == "nanosheet"]
    assert sheets and all(i.id in own for i in sheets)
    assert all(np.sum(own[i.id]["BF"]) < 0.0 for i in sheets)  # they take electrons away


# ---------------------------------------------------------------------------------------------
# layer classes, flags, mechanics
# ---------------------------------------------------------------------------------------------


def _labelled(mm: MaterialMap) -> list:
    return [i for i in mm.instances if i.attrs.get("kind") == "nanosheet"]


def test_isolation_counts_neighbours_by_their_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sparse deposit's sheets are isolated, a crowded one's are not; ``isolated`` is no
    other unit at least half the sheet's length with its centre nearer than the sheet's
    radius twice plus its own (small debris does not count), judged on the world's units
    round the sheet; so a sheet is judged alike in a view twice as coarse, and in a smaller
    view whose edge it lies near."""
    sparse = {**QUIET, "sheet_coverage": 0.005, "sheet_material": "MoS2",
              "sheet_length_um": 0.5, "sheet_length_sigma": 0.3}  # fmt: skip
    crowded = {**sparse, "sheet_coverage": 0.6}
    fr = []
    for spec in (sparse, crowded):
        w = ParticlesOnFilm(3, spec)
        g = Grid(256, 256, 40e-9, *_open_centre(w))
        iso = [i.attrs["isolated"] for i in _labelled(w.render(g))]
        assert len(iso) >= 3
        fr.append(np.mean(iso))
    assert fr[0] > 0.8 and fr[1] < 0.3
    # the definition, on a wide size distribution (big sheets among small ones)
    w = ParticlesOnFilm(5, {**sparse, "sheet_coverage": 0.15, "sheet_length_sigma": 1.0})
    g = Grid(512, 512, 20e-9, *_open_centre(w))
    mm, v = _view_of(w, g, monkeypatch)
    ux, uy, ur, ul, uh, single = v.iso  # the units it judged on, those drying kept
    sh = v.sh
    flags = {i.id: i.attrs["isolated"] for i in _labelled(mm)}
    rows = [q for q in range(sh["x"].size) if int(sh["sid"][q]) in flags]
    assert len(rows) >= 20
    small_only = 0
    for q in rows:
        r = math.sqrt(sh["a"][q] / math.pi)
        d = np.hypot(ux - sh["unit_x"][q], uy - sh["unit_y"][q])
        near = (d < 2.0 * r + ur) & ~(single & (uh == sh["unit_h"][q]))
        want = not np.any(near & (ul >= 0.5 * sh["L"][q]))
        assert flags[int(sh["sid"][q])] == int(want)
        small_only += int(want and np.any(near))
    assert small_only >= 1  # sheets with only small neighbours are isolated
    # one place, three views: 20 nm, 40 nm, and a smaller 20 nm view that cuts sheets at
    # its edge (their neighbours beyond it): a sheet lying in the large views' central box
    # is judged alike in all three
    # (sheets' reach of the view at its least: no drying offsets, no children)
    w = ParticlesOnFilm(5, {**sparse, "sheet_coverage": 0.15, "sheet_bridge_offset": (0.01, 0.01)})
    c = np.array(_open_centre(w))
    h = 4.0e-6  # the half side of the central box
    sh = _sheets_of(w, Grid(512, 512, 20e-9, *c), monkeypatch)
    reach = sh["rb"] * math.sqrt(2.0)
    inner = ((np.abs(sh["x"] - c[0]) + reach < h) & (np.abs(sh["y"] - c[1]) + reach < h)
             & ~sh["member"])  # fmt: skip
    sid = set(sh["sid"][inner].tolist())
    got = [{i.id: i.attrs["isolated"] for i in _labelled(w.render(g)) if i.id in sid}
           for g in (Grid(512, 512, 20e-9, *c), Grid(256, 256, 40e-9, *c),
                     Grid(240, 240, 20e-9, c[0] + 2.0e-6, c[1] + 2.0e-6))]  # fmt: skip
    common = set(got[0]) & set(got[1])
    assert len(common) >= 5
    assert all(got[0][k] == got[1][k] for k in common)
    edge = set(got[0]) & set(got[2])
    assert len(edge) >= 10
    assert all(got[0][k] == got[2][k] for k in edge)


@pytest.mark.parametrize(("cov", "sigma", "seed", "every", "support"),
                         [(0.6, 1.2, 1, False, "continuous"), (0.3, 1.0, 0, True, "continuous"),
                          (0.6, 1.2, 1, True, "continuous"), (0.3, 1.0, 1, True, "holey"),
                          (0.3, 1.0, 1, True, "lacey")])  # fmt: skip
def test_isolation_is_the_world_s_in_views_that_draw_alike(
        cov: float, sigma: float, seed: int, every: bool, support: str,
        monkeypatch: pytest.MonkeyPatch
) -> None:  # fmt: skip
    """A sheet's ``isolated`` is judged on the world's units round the sheet itself, each
    with its own size where drying left it: alike in a wide coarse view and in small sharp
    views cut through it, turned or not, on a continuous film and over a holey or lacey one.
    Classes a view leaves to its field are no neighbours (judging on them costs more than
    the budget): with every class drawn (``every``) the views agree in a deposit whose small
    views would leave a class to the field (seed 0, where the flag flipped that way).
    ``overhang_fraction`` (and the flags read from it, ``roi_thin_over_hole`` among them) is
    the view's, of the sheet's pixels in it: it agrees, to the pixels' resolution of the
    rim, only for a sheet wholly inside both views."""
    if every:
        _draw_all(monkeypatch)
    spec = {**QUIET, "support": support, "holes": "regular", "sheet_coverage": cov,
            "sheet_material": "MoS2", "sheet_length_um": 0.5, "sheet_length_sigma": sigma}  # fmt: skip
    w = ParticlesOnFilm(seed, spec)
    c = np.array(_open_centre(w))

    def flags(g: Grid) -> dict[int, tuple[int, float, bool]]:
        # the flag, the overhang, and whether the sheet lies wholly inside the view
        out = {}
        for i in _labelled(w.render(g)):
            col, row = i.pixels % g.nx, i.pixels // g.nx
            inside = bool(np.all((col > 0) & (col < g.nx - 1) & (row > 0) & (row < g.ny - 1)))
            out[i.id] = (i.attrs["isolated"], i.attrs["overhang_fraction"], inside)
        return out

    wide = flags(Grid(512, 512, 40e-9, *c))
    common = differ = whole = over = 0
    for dx, dy, rot in ((4e-6, 4e-6, 0.0), (-5e-6, 3e-6, 0.0), (2e-6, -6e-6, 0.0),
                        (4e-6, 4e-6, 0.8), (-3e-6, -2e-6, 2.0), (6e-6, -1e-6, 0.0),
                        (-1e-6, 7e-6, 0.0), (0.0, 0.0, 0.4)):  # fmt: skip
        sharp = flags(Grid(128, 128, 20e-9, c[0] + dx, c[1] + dy, rot))
        both = set(wide) & set(sharp)
        common += len(both)
        differ += sum(wide[k][0] != sharp[k][0] for k in both)
        for k in both:
            if wide[k][2] and sharp[k][2]:
                whole += 1
                over += wide[k][1] > 0.02
                assert abs(wide[k][1] - sharp[k][1]) < 0.1, (k, wide[k], sharp[k])
    assert common >= 25
    assert differ == 0
    if support != "continuous":  # sheets over the openings, wholly in both views
        assert whole >= 5 and over >= 3, (whole, over)


def test_roi_and_edge_flags_say_what_they_mean() -> None:
    """``roi_thin_over_hole`` marks isolated, flat sheets of at most 5 layers across a rim;
    ``over_hole`` is half or more over an opening; ``clean_edge`` is off where grains or
    residue sit on the edge or the edge is folded; a fold holds twice its sheet's layers."""
    spec = {**QUIET, "support": "holey", "holes": "regular", "hole_diameter_um": 2.0,
            "hole_pitch_um": 2.6, "sheet_coverage": 0.02, "sheet_material": "MoS2",
            "sheet_length_um": 1.0, "sheet_length_sigma": 0.3, "sheet_monolayer_fraction": 0.7,
            "sheet_fold_fraction": 0.2, "sheet_bend_layer_exponent": 0.0,
            "sheet_bridge_fraction": 1.0, "sheet_associations.edge_particle.rate": 0.6,
            "sheet_associations.edge_particle.material": "TiO2"}  # fmt: skip
    sheets, folds = [], []
    for seed in (8, 9, 10):
        w = ParticlesOnFilm(seed, spec)
        mm = w.render(Grid(512, 512, 25e-9, *_open_centre(w)))
        sheets += _labelled(mm)
        folds += [i for i in mm.instances if i.attrs.get("kind") == "sheet_fold"]
    assert sheets
    roi = [i for i in sheets if i.attrs["roi_thin_over_hole"]]
    assert roi and len(roi) < len(sheets)
    for i in roi:
        a = i.attrs
        assert a["isolated"] and a["layers"] <= 5 and not a["folded"] and not a["crumpled"]
        assert 0.1 <= a["overhang_fraction"] <= 0.95
    for i in sheets:
        a = i.attrs
        assert a["over_hole"] == int(a["overhang_fraction"] >= 0.5)
        if a["edge_particles"] or a["residue_nm"] or a["folded"]:
            assert not a["clean_edge"]
    assert any(i.attrs["clean_edge"] for i in sheets)
    assert any(i.attrs["edge_particles"] and not i.attrs["clean_edge"] for i in sheets)
    assert folds and all(i.attrs["layers"] == 2 * i.attrs["sheet_layers"] for i in folds)


def _params(spec: dict, n: int = 40000) -> dict:
    w = ParticlesOnFilm(1, spec)
    h = _sheets.hash_ints(w.key("test"), np.arange(n))
    z = np.random.default_rng(0).standard_normal(n)
    return w.sheets.params(h, z, chunks=False)


def test_layer_models_draw_their_laws() -> None:
    """Delaminated: the monolayer share, then a geometric tail of the given ratio; equipartition:
    N = (L W / D_ML^2)^(1 / alpha) in the mean of log N; platelet: the thickness range in unit
    layers."""
    f, q = 0.6, 0.4
    prm = _params({**QUIET, "sheet_coverage": 0.01, "sheet_material": "MoS2",
                   "sheet_monolayer_fraction": f, "sheet_multilayer_ratio": q,
                   "sheet_layers_max": 1000})  # fmt: skip
    nl = prm["N"]
    assert np.mean(nl == 1) == pytest.approx(f, abs=0.01)
    assert np.mean(nl == 2) == pytest.approx((1 - f) * (1 - q), abs=0.01)
    assert np.mean(nl == 3) / np.mean(nl == 2) == pytest.approx(q, rel=0.08)
    prm = _params({**QUIET, "sheet_coverage": 0.01, "sheet_material": "MoS2",
                   "sheet_layer_model": "equipartition", "sheet_dml_nm": 5.0,
                   "sheet_area_exponent": 2.5, "sheet_layers_sigma": 0.3,
                   "sheet_layers_max": 5000, "sheet_length_um": 0.5})  # fmt: skip
    pred = np.log(prm["L"] * prm["W"] / (5e-9) ** 2) / 2.5
    assert np.mean(np.log(prm["N"]) - pred) == pytest.approx(0.0, abs=0.02)
    prm = _params({**QUIET, "sheet_coverage": 0.01, "sheet_material": "MoS2",
                   "sheet_layer_model": "platelet", "sheet_thickness_nm": (6.0, 12.0)})
    t = materials.LAYER_NM["MoS2"]
    assert prm["N"].min() == round(6.0 / t) and prm["N"].max() == round(12.0 / t)


def test_the_ring_draws_sheets_and_clusters_by_their_own_strengths() -> None:
    """The sheets' coffee ring is the spec's times ``sheet_coffee_ring_scale``, a cluster's
    times ``sheet_cluster_ring_enrichment`` again."""
    base = {**QUIET, "drop_count": 1, "coffee_ring_strength": 2.0, "sheet_coverage": 0.01}
    out = []
    for scale, enrich in ((0.0, 1.0), (1.0, 1.0), (1.0, 3.0)):
        w = ParticlesOnFilm(4, {**base, "sheet_coffee_ring_scale": scale,
                                "sheet_cluster_ring_enrichment": enrich})  # fmt: skip
        m = w.sheets
        x = np.array([w.drop_x[0] + w.drop_r[0], w.drop_x[0] + 0.3 * w.drop_r[0]])
        y = np.full(2, w.drop_y[0])
        out.append(tuple(m.drop_level(x, y, m.ring(kind)) for kind in ("single", "cluster")))
    (s0, _), (s1, c1), (s3, c3) = out
    assert s0[0] / s0[1] < 1.2 < s1[0] / s1[1]
    assert c1[0] / c1[1] == pytest.approx(s1[0] / s1[1])
    assert c3[0] / c3[1] > 1.5 * s3[0] / s3[1]
    # and the units a view draws follow it: clusters gather in the ring
    w = ParticlesOnFilm(4, {**base, "sheet_coverage": 0.2, "sheet_cluster_fraction": 0.5,
                            "sheet_cluster_ring_enrichment": 4.0})  # fmt: skip
    m = w.sheets
    xs = np.array([w.drop_x[0] + w.drop_r[0] - 2e-6, w.drop_x[0] + 0.3 * w.drop_r[0]])
    f_single = m.factor(xs, np.full(2, w.drop_y[0]), "single")
    f_cluster = m.factor(xs, np.full(2, w.drop_y[0]), "cluster")
    if np.all(f_single > 0.0):
        assert f_cluster[0] / f_cluster[1] > 2.0 * f_single[0] / f_single[1]


def test_wrinkles_branch_for_as_many_generations_as_the_spec_says() -> None:
    gens = []
    for n in (1, 3):
        spec = {**BENDY, "sheet_coverage": 0.05, "sheet_wrinkle_per_um2": 3.0,
                "sheet_association_generations": n,
                "sheet_associations.wrinkle_branch.rate": 6.0}  # fmt: skip
        w = ParticlesOnFilm(2, spec)
        mm = w.render(Grid(512, 512, 10e-9, *_open_centre(w)))
        gens.append(max((i.attrs.get("assoc_generation", 0) for i in mm.instances
                         if i.attrs.get("assoc_rule") == "wrinkle_branch"), default=0))  # fmt: skip
    assert gens[0] == 1 and gens[1] >= 2


@pytest.mark.parametrize("feature", [{"sheet_crumple_fraction": 1.0},
                                     {"sheet_full_scroll_fraction": 1.0},
                                     {"sheet_fold_fraction": 1.0, "sheet_folds_mean": 2.0}])
def test_children_sit_on_the_outline_their_sheet_is_drawn_with(feature: dict) -> None:
    """Grains on a sheet's edge (inside it) lie on the sheet as drawn -- crumpled, rolled or
    folded --, not on its flat outline."""
    spec = {**BENDY, **feature, "sheet_coverage": 0.2, "sheet_material": "Ti3C2Tx",
            "sheet_length_um": 1.0, "sheet_associations.edge_particle.rate": 4.0,
            "sheet_associations.edge_particle.size_um": [0.02, 0.03]}  # fmt: skip
    w = ParticlesOnFilm(6, spec)
    mm = w.render(Grid(512, 512, 10e-9, *_open_centre(w)))
    by_id = {i.id: i for i in mm.instances}
    grains = [i for i in mm.instances if i.cls == "particle" and i.attrs.get("kind") == "on_sheet"]
    assert len(grains) >= 10
    on = []
    for gr in grains:
        sheet = by_id.get(gr.parent_id)
        if sheet is None:
            continue
        cover = set(sheet.pixels.tolist())
        for child in mm.instances:  # the sheet's own drawn pixels include its scroll's
            if child.parent_id == sheet.id and child.cls in ("scroll", "fold"):
                cover |= set(child.pixels.tolist())
        on.append(np.mean([q in cover for q in gr.pixels.tolist()]))
    assert on and np.mean(on) > 0.8


class _MP:
    """A monkeypatch for ``_sheets_of`` outside a test's own (it restores what it sets)."""

    def setattr(self, obj: Any, name: str, value: Any) -> None:
        setattr(obj, name, value)


def _dense_sheet_view() -> tuple[ParticlesOnFilm, Grid, dict]:
    """A small view on a 30 um sheet whose grains are drawn at a dense rate, and the spec."""
    spec = {**QUIET, "sheet_coverage": 0.002, "sheet_material": "Ti3C2Tx",
            "sheet_length_um": 30.0, "sheet_length_sigma": 0.05, "sheet_lw_ratio": (1.0, 1.2),
            "sheet_associations.basal_particle.rate": 200.0,
            "sheet_associations.basal_particle.size_um": [0.01, 0.02]}  # fmt: skip
    w = ParticlesOnFilm(2, {**spec, "sheet_coverage": 0.05})
    c = np.array(_open_centre(w))
    found = None
    for k in range(30):  # a coarse view round the square, then a small view on a sheet
        q = c + np.random.default_rng(k).uniform(-30e-6, 30e-6, 2)
        sh = _sheets_of(w, Grid(128, 128, 1e-6, *q), _MP())
        if sh and np.any(sh["L"] > 20e-6):
            j = int(np.argmax(sh["L"]))
            found = (float(sh["x"][j]), float(sh["y"][j]))
            break
    assert found is not None
    return w, Grid(256, 256, 4e-9, *found), spec


def test_dense_rules_on_a_large_sheet_draw_grains_in_the_view() -> None:
    """A small view of the sheet holds its grains; a rate past the rule's cap is refused
    (the cost of the view is ``test_dense_rules_on_a_large_sheet_cost_what_the_view_shows``)."""
    w, g, spec = _dense_sheet_view()
    mm = w.render(g)
    grains = [i for i in mm.instances if i.cls == "particle"]
    assert len(grains) > 20
    with pytest.raises(ValueError):
        ParticlesOnFilmSpec.from_dict({**spec, "sheet_associations.basal_particle.rate": 2e3})


@pytest.mark.slow
def test_dense_rules_on_a_large_sheet_cost_what_the_view_shows() -> None:
    """Grains over a 30 um sheet at a dense rate: only the cells near a small view are made."""
    w, g, _ = _dense_sheet_view()
    w.render(g)
    clock = Clock()
    dt = min(clock.time(w.render, g) for _ in range(3))
    clock.check(1e3 * dt, 20.0, "dense rules on a 30 um sheet, 256^2 view")
