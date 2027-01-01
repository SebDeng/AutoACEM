"""The particles-on-film world: spec, contract, determinism, views agreeing, hierarchy,
mass at every level of detail, drying over holes, the building blocks and cost."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from _timing import Clock
from _world_contract import check_map
from autoacem_scene import labels
from autoacem_scene.materials import PHASES
from autoacem_scene.types import Grid, MaterialMap
from autoacem_scene.worlds import _particles as P
from autoacem_scene.worlds.particles_on_film import (
    ParticlesOnFilm,
    ParticlesOnFilmSpec,
    spec_key_problem,
)

#: Every class the world (its carrier included) may emit.
CLASSES = {
    "grid_bar", "square", "support_aC", "support_SiNx", "support_broken", "hole",
    "contamination", "particle", "aggregate", "agglomerate", "coffee_ring", "residue",
    "salt_crystal", "dust", "island",
}  # fmt: skip

#: A sample holding every kind of object within a few tens of micrometres.
RICH = {
    "particle_coverage": 0.05,
    "agglomerate_fraction": 0.2,
    "island_per_100um2": 1.0,
    "salt_per_100um2": 5.0,
    "salt_square_fraction": 1.0,
    "dust_per_mm2": 2000.0,
    "residue_halo_fraction": 0.5,
    "square_empty_fraction": 0.0,
    "drop_count": 0,
    "contamination_per_square": 2.0,
}

#: Isolated spheres only, moderately dense, no drop: for exact bookkeeping.
PLAIN = {
    "particle_coverage": 0.02,
    "aggregate_particles_median": 1.0,
    "aggregate_particles_sigma": 0.0,
    "agglomerate_fraction": 0.0,
    "island_per_100um2": 0.0,
    "salt_per_100um2": 0.0,
    "dust_per_mm2": 0.0,
    "residue_halo_fraction": 0.0,
    "residue_film_nm": 0.0,
    "drop_count": 0,
    "square_empty_fraction": 0.0,
    "square_density_sigma": 0.0,
    "square_gradient": 0.0,
    "patch_sparse_fraction": 0.0,
    "support": "continuous",
    "square_broken_fraction": 0.0,
    "contamination_per_square": 0.0,
    "bar_enrichment": 0.0,
    **{f"shape_{n}": 0.0 for n in P.SHAPES},
    "shape_sphere": 1.0,
}


def _open_centre(w: ParticlesOnFilm, near: tuple[float, float] = (0.0, 0.0)) -> tuple:
    i, j = w.cell_of(*near)
    x0, y0, x1, y1 = w.open_box(int(i[0]), int(j[0]))
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def _compact_mass(mm: MaterialMap, phases: tuple[str, ...]) -> float:
    """Particle material in the view: nm x pixels, summed over the compact phases."""
    return float(sum(mm.amounts[k].astype(np.float64).sum() for k in phases if k in mm.amounts))


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def test_spec_defaults_round_trip_and_are_json() -> None:
    s = ParticlesOnFilmSpec()
    d = s.to_dict()
    json.dumps(d)
    assert ParticlesOnFilmSpec.from_dict(d) == s
    assert ParticlesOnFilmSpec.from_dict(json.loads(json.dumps(d))) == s
    # numpy numbers are numbers; ranges take lists
    s2 = ParticlesOnFilmSpec.from_dict({"particle_diameter_nm": np.float32(12.0),
                                        "rod_aspect": [2, 4]})  # fmt: skip
    assert s2.particle_diameter_nm == 12.0 and s2.rod_aspect == (2, 4)


def test_from_dict_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown"):
        ParticlesOnFilmSpec.from_dict({"particle_diamater_nm": 3.0})
    assert spec_key_problem("particle_coverage") is None
    assert "unknown" in str(spec_key_problem("particle_coverag"))


@pytest.mark.parametrize(
    "bad",
    [
        {"particle_coverage": -0.1},
        {"aggregate_df": 3.5},
        {"material": "unobtainium"},
        {"material": "graphene"},  # a layered phase
        {"support": "none"},
        {"grid_material": "Fe"},
        {"hole_keep_fraction": 1.5},
        {"rod_aspect": (0.5, 2.0)},
        {"drop_radius_um": (100.0, 200.0)},  # narrower than twice the ring
        {"shell_material": "unobtainium"},
        {**{f"shape_{n}": 0.0 for n in P.SHAPES}},
        {"particle_diameter_nm": (10.0, 20.0)},  # a range for a number
        {"rod_aspect": 3.0},  # a number for a range
        {"hole_diameter_um": 5.0, "hole_pitch_um": 4.0},  # the carrier's own checks
        {"drop_count": 2.0},
    ],
)
def test_spec_rejects_bad_values(bad: dict) -> None:
    with pytest.raises(ValueError):
        ParticlesOnFilmSpec.from_dict(bad)


def test_world_reports_phases_extent_and_placement() -> None:
    w = ParticlesOnFilm(3, {"shell_material": "SiO2", "shell_fraction": 0.5,
                            "catalyst_material": "Pt", "catalyst_loading_wt": 0.1})  # fmt: skip
    ph = w.phases()
    assert {"a-C", "hydrocarbon", "Au", "SiO2", "Pt", "NaCl", "cellulose"} <= set(ph)
    assert all(k in PHASES for k in ph)
    x0, _, x1, _ = w.extent_m()
    assert x1 - x0 == pytest.approx(3050e-6)
    boxes, weights = w.placement_boxes(), w.placement_weights()
    assert boxes.shape == (weights.size, 4) and np.all(weights > 0)
    # views are drawn toward the deposit: the empty squares are drawn less
    d = w.density_at(0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3]))
    assert np.mean(weights[d > np.median(d)]) > np.mean(weights[d <= np.median(d)])


# ---------------------------------------------------------------------------------------------
# contract, determinism, views
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fov", "n", "rot", "mirror"),
    [(1e-6, 128, 0.0, False), (5e-6, 128, 0.7, True), (30e-6, 160, 2.1, False),
     (300e-6, 128, 0.4, True), (3.2e-3, 96, 0.0, False)],
)  # fmt: skip
def test_render_meets_the_contract(fov: float, n: int, rot: float, mirror: bool) -> None:
    w = ParticlesOnFilm(7, RICH)
    c = _open_centre(w, (40e-6, -30e-6)) if fov < 1e-3 else (0.0, 0.0)
    mm = w.render(Grid(n, n, fov / n, *c, rot, mirror))
    check_map(mm, w.phases(), CLASSES)
    assert {i.cls for i in mm.instances} <= set(labels.VOCABULARY)
    assert len(mm.footprints) <= 1


def test_render_is_deterministic_and_seeded() -> None:
    g = Grid(128, 128, 8e-9, *_open_centre(ParticlesOnFilm(1, RICH)), 0.3)
    a, b = ParticlesOnFilm(1, RICH).render(g), ParticlesOnFilm(1, RICH).render(g)
    assert a.amounts.keys() == b.amounts.keys()
    for k in a.amounts:
        np.testing.assert_array_equal(a.amounts[k], b.amounts[k])
    assert [(i.id, i.parent_id, i.cls, i.attrs) for i in a.instances] == [
        (i.id, i.parent_id, i.cls, i.attrs) for i in b.instances
    ]
    np.testing.assert_array_equal(a.footprints[0].coverage, b.footprints[0].coverage)
    c = ParticlesOnFilm(2, RICH).render(g)
    assert not np.array_equal(a.amounts["Au"], c.amounts.get("Au", np.zeros(g.shape)))


def _block_mean(a: np.ndarray, k: int) -> np.ndarray:
    return a.reshape(a.shape[0] // k, k, a.shape[1] // k, k).mean(axis=(1, 3))


@pytest.mark.parametrize("rot", [0.0, 0.45])
def test_overlapping_views_agree_after_area_averaging(rot: float) -> None:
    """A coarse view and a fine one tiling part of it hold the same particles."""
    w = ParticlesOnFilm(31, dict(PLAIN, particle_diameter_nm=30.0, particle_coverage=0.05))
    cx, cy = _open_centre(w)
    coarse = Grid(128, 128, 40e-9, cx, cy, rot)
    fx, fy = coarse.pixel_to_world(60.0, 70.0)
    fine = Grid(320, 320, 8e-9, float(fx), float(fy), rot)
    mc, mf = w.render(coarse), w.render(fine)
    # the fine view covers coarse columns 28..92 and rows 38..102
    a = mc.amounts["Au"][38:102, 28:92].astype(np.float64)
    b = _block_mean(mf.amounts["Au"].astype(np.float64), 5)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9
    # particles straddling the overlap's edge move mass across it
    edge = a.size**0.5 * 4 * (30e-9 / 40e-9) * a.max() / 4
    assert abs(a.sum() - b.sum()) <= 0.03 * a.sum() + edge


@pytest.mark.parametrize(("rot", "mirror"), [(1.0, False), (2.4, True)])
def test_a_rotated_view_sees_the_same_particles(rot: float, mirror: bool) -> None:
    w = ParticlesOnFilm(13, dict(RICH, residue_halo_fraction=0.0))
    c = _open_centre(w, (35e-6, -40e-6))
    a = Grid(256, 256, 10e-9, *c)
    b = Grid(256, 256, 10e-9, *c, rotation_rad=rot, mirror=mirror)
    ma, mb = w.render(a), w.render(b)
    r = 0.42 * a.fov_x_m

    def inside(g: Grid, pix: np.ndarray) -> np.ndarray:
        x, y = g.pixel_to_world(pix % g.nx + 0.5, pix // g.nx + 0.5)
        return np.hypot(x - c[0], y - c[1]) < r

    def objects(mm: MaterialMap, g: Grid) -> set[int]:
        return {i.id for i in mm.instances if i.cls in ("particle", "aggregate")
                and np.all(inside(g, i.pixels))}  # fmt: skip

    fa, fb = objects(ma, a), objects(mb, b)
    assert len(fa) >= 5
    assert len(fa & fb) >= 0.9 * max(len(fa), len(fb))
    for key in w.compact_phases:
        tot = []
        for g, mm in ((a, ma), (b, mb)):
            j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
            x, y = g.pixel_to_world(j, i)
            m = np.hypot(x - c[0], y - c[1]) < r
            tot.append(float(mm.amounts.get(key, np.zeros(g.shape))[m].sum()))
        assert tot[1] == pytest.approx(tot[0], rel=0.03, abs=1e-3 * a.nx), key


# ---------------------------------------------------------------------------------------------
# hierarchy and labels
# ---------------------------------------------------------------------------------------------


def test_hierarchy_levels() -> None:
    w = ParticlesOnFilm(5, RICH)
    c = _open_centre(w, (20e-6, 20e-6))
    seen = set()
    for fov, n in ((2e-6, 256), (12e-6, 256)):
        mm = w.render(Grid(n, n, fov / n, *c, 0.2))
        by_id = {i.id: i for i in mm.instances}
        allowed = {
            "particle": {"aggregate", "agglomerate", "island", "support_aC", "square",
                         "grid_bar"},
            "aggregate": {"agglomerate", "support_aC", "square", "grid_bar"},
            "island": {"support_aC", "square", "grid_bar"},
            "agglomerate": {"support_aC", "square", "grid_bar"},
            "residue": {"support_aC", "square", "grid_bar", "agglomerate"},
            "salt_crystal": {"support_aC", "square", "grid_bar"},
        }
        for inst in mm.instances:
            seen.add(inst.cls)
            if inst.cls in allowed and inst.parent_id:
                assert by_id[inst.parent_id].cls in allowed[inst.cls], inst.cls
            if inst.cls in ("dust", "coffee_ring"):
                assert inst.parent_id == 0 or by_id[inst.parent_id].cls == "grid_bar"
        for inst in mm.instances:
            if inst.cls == "particle" and inst.attrs.get("aggregate"):
                # a particle names its aggregate, and hangs from it when it is labelled
                agg = by_id.get(int(inst.attrs["aggregate"]))
                assert agg is None or inst.parent_id == agg.id
    assert {"particle", "aggregate", "agglomerate", "residue"} <= seen


def test_particles_carry_their_attributes() -> None:
    # no dust: a grain microns thick under the view would make it opaque (and SiO2 its own)
    w = ParticlesOnFilm(9, dict(RICH, catalyst_material="Pt", catalyst_loading_wt=0.1,
                                catalyst_diameter_nm=4.0, shell_material="SiO2",
                                shell_fraction=0.5, particle_diameter_nm=25.0,
                                dust_per_mm2=0.0))  # fmt: skip
    # two views, so the support particles' shapes are a sample of more than a few
    mm, other = (w.render(Grid(256, 256, 2e-9, *_open_centre(w, near)))
                 for near in ((0.0, 0.0), (40e-6, 0.0)))  # fmt: skip
    parts = [i for i in mm.instances + other.instances
             if i.cls == "particle" and not i.attrs.get("crowd")]  # fmt: skip
    assert len(parts) > 20
    shapes = set()
    for p in parts:
        a = p.attrs
        assert a["diameter_nm"] > 0 and a["projected_diameter_nm"] > 0
        assert a["over_hole"] in (0, 1) and a["on_ultrathin"] in (0, 1)
        assert a["nn_distance_nm"] == -1.0 or a["nn_distance_nm"] > 0
        shapes.add(a["shape"])
        assert a["material"] in ("Au", "Pt")
        if a["material"] == "Au":
            assert a["shape"] in P.SHAPES and a["crystal"] == "Au"
    assert any(p.attrs.get("kind") == "catalyst" for p in parts)
    assert any("shell_nm" in p.attrs for p in parts)
    assert "SiO2" in mm.amounts and "Pt" in mm.amounts
    assert len(shapes) >= 3


def test_coffee_ring_salt_and_dust_are_labelled() -> None:
    spec = dict(RICH, drop_count=1, drop_radius_um=(1200.0, 1200.0), drop_offset_um=0.0,
                coffee_ring_width_um=(60.0, 60.0), coffee_ring_strength=5.0)  # fmt: skip
    w = ParticlesOnFilm(4, spec)
    ring = w.render(Grid(128, 128, 4e-6, 1200e-6 - 40e-6, 0.0))
    assert any(i.cls == "coffee_ring" for i in ring.instances)
    # a view inside the band shows no ring object: the band fills it
    inside = w.render(Grid(128, 128, 0.2e-6, 1200e-6 - 40e-6, 0.0))
    assert not any(i.cls == "coffee_ring" for i in inside.instances)
    # the ring is denser than the interior
    assert w.density_at(1200e-6 - 30e-6, 0.0)[0] > 2.0 * w.density_at(600e-6, 0.0)[0] > 0.0
    found = set()
    for k in range(6):
        c = _open_centre(w, (k * 90e-6, -k * 70e-6))
        mm = w.render(Grid(256, 256, 200e-9, *c))
        found |= {i.cls for i in mm.instances}
    assert {"salt_crystal", "dust"} <= found


# ---------------------------------------------------------------------------------------------
# mass and level of detail
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("spec", [PLAIN, dict(PLAIN, aggregate_particles_median=20.0,
                                               aggregate_particles_sigma=0.5)])  # fmt: skip
def test_level_of_detail_conserves_mass(spec: dict) -> None:
    """The same 6 um square at 48 px (aggregates whole), 96, 192 and 768 px (particles
    resolved) holds the same material: every level of the trees holds its volume."""
    w = ParticlesOnFilm(21, dict(spec, particle_diameter_nm=15.0))
    c = _open_centre(w)
    masses = []
    for n in (48, 96, 192, 768):
        mm = w.render(Grid(n, n, 6e-6 / n, *c))
        masses.append(_compact_mass(mm, w.compact_phases) * (6e-6 / n) ** 2)
    assert masses[0] > 0
    for m in masses[1:]:
        assert m == pytest.approx(masses[0], rel=0.02)


def test_the_field_holds_the_objects_mass_in_expectation() -> None:
    """A wide view renders the many small classes as a per-pixel Poisson field; a sharper
    view of the same place draws them; their material agrees within its noise."""
    w = ParticlesOnFilm(8, dict(PLAIN, particle_diameter_nm=8.0, particle_coverage=0.05))
    c = _open_centre(w)
    coarse = w.render(Grid(64, 64, 40e-6 / 64, *c))
    fine = w.render(Grid(1024, 1024, 40e-6 / 1024, *c))
    mc = _compact_mass(coarse, w.compact_phases) * (40e-6 / 64) ** 2
    mf = _compact_mass(fine, w.compact_phases) * (40e-6 / 1024) ** 2
    assert mc == pytest.approx(mf, rel=0.05)


@pytest.mark.parametrize(("rot", "mirror"), [(math.pi / 4, False), (1.0, True)])
def test_a_turned_field_draws_each_pixel_on_its_own(rot: float, mirror: bool) -> None:
    """The field's count in a pixel is keyed by the pixel's index on the view's own lattice
    and its turn: keyed on the world's axes, two pixel
    centres of a turned view in one world cell drew one count, so sparse sub-pixel particles
    came in identical twin pixels. Pairs of pixels sharing a world cell are occupied
    together about as often as independent pixels."""
    w = ParticlesOnFilm(7, dict(PLAIN, particle_diameter_nm=20.0, particle_coverage=0.002))
    g = Grid(256, 256, 0.2e-6, *_open_centre(w), rot, mirror)
    au = w.render(g).amounts["Au"].astype(np.float64).ravel()
    j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
    x, y = (np.asarray(a).ravel() for a in g.pixel_to_world(j, i))
    cell = np.floor(x / g.pixel_m).astype(np.int64) * (1 << 32) + np.floor(y / g.pixel_m).astype(
        np.int64)
    _, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
    twin = np.flatnonzero(cnt[inv] == 2)
    twin = twin[np.argsort(inv[twin], kind="stable")]
    a, b = twin[0::2], twin[1::2]
    assert a.size > 1000  # a turned lattice puts many pixel pairs in one world cell
    occ = au > 0.0
    assert 0.002 < occ.mean() < 0.4  # a sparse field
    both = float(np.mean(occ[a] & occ[b]))
    assert both < 2.0 * occ.mean() ** 2 + 2e-3, (both, occ.mean() ** 2)
    assert float(np.mean((au[a] == au[b]) & occ[a])) < 2.0 * occ.mean() ** 2 + 2e-3


@pytest.mark.parametrize(("n", "rot", "mirror"), [(255, 0.0, False), (255, math.pi / 2, False),
                                                  (256, 0.0, True), (255, math.pi, False)])
def test_a_field_on_round_coordinates_draws_each_pixel_on_its_own(n: int, rot: float,
                                                                  mirror: bool) -> None:
    """A view centred on round stage coordinates (an odd count of pixels on a multiple of the
    pixel, an even one on a half multiple) puts its pixel centres on the cells' edges of the
    world-anchored lattice. Floored one by one, float error put pairs of them in one cell, so
    they drew one count, as twin pixels (15064 pairs of
    a 255² view shared a key). Counted from the view's first pixel, every pixel has its own
    key, a view on the same lattice at other round coordinates gives the pixels they share
    the same keys, and the two views' field agrees there."""
    from autoacem_scene.worlds.particles_on_film import _Render

    w = ParticlesOnFilm(7, dict(PLAIN, particle_diameter_nm=20.0, particle_coverage=0.002))
    p = 0.2e-6
    half = 0.0 if n % 2 else 0.5
    cx, cy = ((round(v / p) + half) * p for v in _open_centre(w))
    views = [Grid(n, n, p, cx, cy, rot, mirror),
             Grid(n, n, p, cx + 37 * p, cy - 21 * p, rot, mirror)]  # fmt: skip
    keys, amounts = [], []
    for g in views:
        j, i = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
        x, y = (np.asarray(a).ravel() for a in g.pixel_to_world(j, i))
        ix, iy, _ = _Render(w, g)._lattice_index(x, y)
        key = ix * (1 << 32) + iy
        assert np.unique(key).size == n * n
        # the pixel's place, to a hundredth of a pixel
        place = np.round(x / p * 100).astype(np.int64) * (1 << 32) + np.round(y / p * 100)
        keys.append(dict(zip(place.tolist(), key.tolist(), strict=True)))
        amounts.append(dict(zip(place.tolist(), w.render(g).amounts["Au"].ravel().tolist(),
                                strict=True)))  # fmt: skip
    both = set(keys[0]) & set(keys[1])
    assert len(both) > n * n // 2
    assert all(keys[0][k] == keys[1][k] for k in both)
    assert sum(amounts[0][k] > 0.0 for k in both) > 100
    assert all(amounts[0][k] == amounts[1][k] for k in both)


#: A crowded film of small carbon-black primaries in fractal aggregates: tens of thousands of
#: particles of 1-2 px in a 20 um view, the case the leaf budget exists for.
CROWDED = dict(
    PLAIN, material="carbon_black", particle_diameter_nm=45.0, particle_coverage=0.3,
    aggregate_particles_median=20.0, aggregate_particles_sigma=0.5,
)  # fmt: skip


def test_the_leaf_budget_keeps_mass_and_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """Over the leaf budget, trees of particles under two pixels stop at sub-clusters: the
    same material in the same place, a fraction of the particles drawn one by one."""
    from autoacem_scene.worlds import particles_on_film as pof

    w = ParticlesOnFilm(12, CROWDED)
    g = Grid(512, 512, 20e-6 / 512, *_open_centre(w))
    drawn: list[int] = []
    real = pof._Render._particles

    def spy(self, x, *a, **k):
        drawn.append(x.size)
        return real(self, x, *a, **k)

    monkeypatch.setattr(pof._Render, "_particles", spy)
    cut = w.render(g)
    n_cut, budget = sum(drawn), pof._MAX_LEAVES
    monkeypatch.setattr(pof, "_MAX_LEAVES", 10**9)
    drawn.clear()
    full = w.render(g)
    n_full = sum(drawn)
    assert n_full > 20_000 and n_cut < 0.7 * n_full, (n_full, n_cut)  # the budget engaged
    assert n_cut <= 1.2 * budget
    a = _compact_mass(cut, w.compact_phases)
    b = _compact_mass(full, w.compact_phases)
    assert a == pytest.approx(b, rel=0.01)
    ka = _block_mean(cut.amounts["carbon_black"].astype(np.float64), 8)
    kb = _block_mean(full.amounts["carbon_black"].astype(np.float64), 8)
    assert np.corrcoef(ka.ravel(), kb.ravel())[0, 1] > 0.97


def test_the_shape_sample_budget_keeps_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    """One sample a pixel instead of 2 x 2 for small shapes: the same mass, nearly the same
    image."""
    from autoacem_scene.worlds import particles_on_film as pof

    spec = dict(PLAIN, particle_diameter_nm=12.0, particle_coverage=0.06, shape_sphere=0.2,
                shape_cube=0.4, shape_octahedron=0.4, shape_fragment=0.4)  # fmt: skip
    w = ParticlesOnFilm(3, spec)
    g = Grid(256, 256, 1e-6 / 256, *_open_centre(w), 0.3)
    fine = w.render(g)
    monkeypatch.setattr(pof, "_MAX_SHAPE_SAMPLES", 0.0)
    coarse = w.render(g)
    a = _compact_mass(fine, w.compact_phases)
    b = _compact_mass(coarse, w.compact_phases)
    assert a > 0 and b == pytest.approx(a, rel=1e-3)
    ka = _block_mean(fine.amounts["Au"].astype(np.float64), 4)
    kb = _block_mean(coarse.amounts["Au"].astype(np.float64), 4)
    assert np.corrcoef(ka.ravel(), kb.ravel())[0, 1] > 0.98


def test_residue_halos_hold_their_hydrocarbon_at_every_pixel_size() -> None:
    """Halos under a pixel go into their pixel, those in a field or in an agglomerate's
    sub-cluster in expectation: the hydrocarbon of a view does not depend on its pixels."""
    spec = dict(PLAIN, residue_halo_fraction=0.6, particle_diameter_nm=10.0,
                aggregate_particles_median=4.0, aggregate_particles_sigma=0.5,
                agglomerate_fraction=0.3)  # fmt: skip
    w = ParticlesOnFilm(4, spec)
    c = _open_centre(w)
    tot = []
    for n in (64, 256, 1024):
        mm = w.render(Grid(n, n, 20e-6 / n, *c))
        tot.append(float(mm.amounts["hydrocarbon"].astype(np.float64).sum()) * (20e-6 / n) ** 2)
    assert tot[0] > 0
    for t in tot[1:]:
        assert t == pytest.approx(tot[0], rel=0.04)


def test_large_labelled_halos_hold_their_hydrocarbon() -> None:
    """Halos many pixels across, labelled one by one (the analytic lens), hold what the
    same halos hold as a coarse view's field."""
    spec = dict(PLAIN, residue_halo_fraction=1.0, residue_halo_um=(0.2, 0.4),
                particle_diameter_nm=10.0, particle_coverage=0.0001)  # fmt: skip
    w = ParticlesOnFilm(4, spec)
    c = _open_centre(w)
    tot = []
    for n in (32, 512):
        mm = w.render(Grid(n, n, 4e-6 / n, *c))
        if n == 512:  # few enough that every halo in view is labelled
            assert sum(1 for i in mm.instances if i.cls == "residue") > 5
        tot.append(float(mm.amounts["hydrocarbon"].astype(np.float64).sum()) * (4e-6 / n) ** 2)
    assert tot[1] == pytest.approx(tot[0], rel=0.02)


def test_crowded_halos_merge_into_a_coat() -> None:
    """Halos that overlap by tens merge into a coat a few halo thicknesses thick, at every
    level of detail, instead of piling into hundreds of nanometres."""
    spec = dict(PLAIN, particle_diameter_nm=5.0, particle_coverage=0.3,
                residue_halo_fraction=1.0, residue_halo_um=(0.1, 0.1),
                residue_halo_nm=(10.0, 10.0), residue_halo_stack=3.0,
                agglomerate_fraction=0.2)  # fmt: skip
    w = ParticlesOnFilm(4, spec)
    assert w.halo_overlap_free(1.0) > 20.0  # tens of halos over every point
    c = _open_centre(w)
    tot = []
    for n in (64, 512):
        mm = w.render(Grid(n, n, 2e-6 / n, *c))
        hc = mm.amounts["hydrocarbon"].astype(np.float64)
        assert np.percentile(hc, 99) < 1.5 * 3.0 * 10.0 * 1.5, n  # a lens of the coat, at most
        tot.append(float(hc.sum()) * (2e-6 / n) ** 2)
    assert tot[1] == pytest.approx(tot[0], rel=0.05)


def test_trees_hold_their_volume_at_every_cut() -> None:
    n = np.array([1, 2, 7, 64, 1000])
    vol = np.array([1.0, 2.0, 7.0, 64.0, 1000.0]) * 1e-24
    h = np.arange(5, dtype=np.uint64) * np.uint64(977) + np.uint64(5)
    a = np.full(5, 5e-9)
    for stop in (0.0, 5e-9, 20e-9, 1e-6):
        nodes = P.expand(np.zeros(5), np.zeros(5), n, vol, h, a, 1.8, 1.3, np.full(5, 0.2),
                         stop, None, lambda v, r: np.zeros(v.size))  # fmt: skip
        tot = np.bincount(nodes.root, nodes.vol, minlength=5)
        np.testing.assert_allclose(tot, vol, rtol=1e-12)
        units = np.bincount(nodes.root, nodes.n, minlength=5)
        np.testing.assert_array_equal(units, n)
        # the centre of mass stays where the root is
        cx = np.bincount(nodes.root, nodes.x * nodes.vol, minlength=5) / vol
        assert np.abs(cx).max() < 1e-12
    # a cut deeper in the tree shares every node a shallower one reached
    full = P.expand(np.zeros(5), np.zeros(5), n, vol, h, a, 1.8, 1.3, np.full(5, 0.2), 0.0,
                    None, lambda v, r: np.zeros(v.size))  # fmt: skip
    lo = sorted(zip(full.root.tolist(), full.lo.tolist(), full.x.tolist(), strict=True))
    assert len(lo) == int(n.sum())
    # the radius of gyration of a big cluster follows the prescribed law
    big = full.root == 4
    xs, ys, vs = full.x[big], full.y[big], full.vol[big]
    rg2d = math.sqrt(float(np.sum(vs * (xs**2 + ys**2)) / np.sum(vs)))
    rg3d = float(P.rg(np.array([1000]), np.array([5e-9]), 1.8, 1.3)[0])
    assert 0.5 * rg3d < rg2d < 1.2 * rg3d  # the projection keeps about sqrt(2/3) of it


def test_shapes_integrate_to_their_volume() -> None:
    code = np.array([P.SPHERE, P.CUBE, P.OCTAHEDRON, P.DECAHEDRON, P.ROD, P.PLATE, P.PLATE,
                     P.FRAGMENT])  # fmt: skip
    v = np.full(code.size, 1e-24)
    u = np.zeros((code.size, 2 + P.FRAGMENT_VERTICES))
    u[:, 0] = 0.5
    u[6, 1] = 1.0  # hexagonal plate
    u[7, 2:] = np.linspace(-0.8, 0.8, P.FRAGMENT_VERTICES)
    sh = P.shapes_from_volume(code, v, np.array([1, 1, 1, 1, 4.0, 6.0, 6.0, 1.5]), u)
    for k in range(code.size):
        side = 1.05 * sh.ext[k]
        g = np.linspace(-side, side, 801)
        du = g[1] - g[0]
        uu, vv = np.meshgrid(g, g)
        t = P.thickness(sh, np.array([k]), uu.reshape(1, -1), vv.reshape(1, -1))[0]
        assert t.sum() * du * du == pytest.approx(1e-24, rel=0.01), P.SHAPES[code[k]]
        assert (t > 0).sum() * du * du == pytest.approx(sh.area[k], rel=0.02)
        assert t.max() == pytest.approx(sh.tmax[k], rel=0.02)


def test_stamps_keep_the_volume_in_view() -> None:
    g = Grid(64, 64, 1e-9, 0.0, 0.0, 0.6, True)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-20e-9, 20e-9, 40), rng.uniform(-20e-9, 20e-9, 40)
    for st in (P.box_stamp(g, x, y, np.full(40, 0.5e-18)),
               P.box_stamp(g, x, y, np.full(40, 4e-18)),
               P.round_stamp(g, x, y, np.full(40, 2e-9))[0]):  # fmt: skip
        np.testing.assert_allclose(st.weight.sum(axis=1), 1.0, rtol=1e-9)
    code = np.full(40, P.OCTAHEDRON)
    sh = P.shapes_from_volume(code, np.full(40, 300e-27), np.ones(40),
                              np.zeros((40, 2 + P.FRAGMENT_VERTICES)))  # fmt: skip
    st, hit = P.shape_stamp(g, x, y, rng.uniform(0, 6, 40), sh, np.arange(40))
    assert hit.all()
    np.testing.assert_allclose(st.weight.sum(axis=1), 1.0, rtol=1e-9)
    # clipped stamps of particles larger than the view: their in-view share only
    big = P.shapes_from_volume(np.zeros(1, np.int64), np.array([4.0 / 3.0 * math.pi * 1e-21]),
                               np.ones(1), np.zeros((1, 2 + P.FRAGMENT_VERTICES)))  # fmt: skip
    e = P.shape_entries_clipped(g, np.zeros(1), np.zeros(1), np.zeros(1), big, np.arange(1),
                                np.array([4.0 / 3.0 * math.pi * 1e-21]))  # fmt: skip
    assert e.flat.size == 64 * 64 and 0.0 < e.weight.sum() < 0.2
    # large particles stamped together, their outline's pixels supersampled: the volume in
    # the window, the projected area to a few percent, the centre of mass where it belongs
    g2 = Grid(256, 256, 1e-9, 0.0, 0.0, 0.4, True)
    n = 12
    for code in (P.CUBE, P.OCTAHEDRON, P.PLATE, P.FRAGMENT):
        u = np.zeros((n, 2 + P.FRAGMENT_VERTICES))
        u[:, 0] = 0.6
        u[:, 2:] = rng.uniform(-1, 1, (n, P.FRAGMENT_VERTICES))
        sh = P.shapes_from_volume(np.full(n, code), np.full(n, 3e-24), np.full(n, 4.0), u)
        xs, ys = rng.uniform(-60e-9, 60e-9, n), rng.uniform(-60e-9, 60e-9, n)
        st, hit = P.shape_stamp(g2, xs, ys, rng.uniform(0, 6, n), sh, np.arange(n), None,
                                False, True)  # fmt: skip
        assert hit.all() and np.all(st.cover <= 1.0)
        np.testing.assert_allclose(st.weight.sum(axis=1), 1.0, rtol=1e-9)
        np.testing.assert_allclose(st.cover.sum(axis=1) * 1e-18, sh.area, rtol=0.03)
        col, row = g2.world_to_pixel(xs, ys)
        cj = (st.weight * (st.flat % g2.nx + 0.5)).sum(axis=1)
        ci = (st.weight * (st.flat // g2.nx + 0.5)).sum(axis=1)
        if code != P.FRAGMENT:  # a fragment's centre of mass is not its centre
            assert np.abs(cj - col).max() < 0.05 and np.abs(ci - row).max() < 0.05


def test_statistics() -> None:
    u = (np.arange(1, 10000) - 0.5) / 9999
    z = P.norm_ppf(u)
    assert abs(z.mean()) < 1e-3 and z.std() == pytest.approx(1.0, rel=2e-3)
    assert P.norm_ppf(np.array([0.975]))[0] == pytest.approx(1.959964, abs=1e-5)
    t = P.truncated_normal(u, 0.5, 2.0)
    assert t.min() >= 0.5 and t.max() <= 2.0
    for lam in (0.3, 4.0, 40.0):
        k = P.poisson_draw(u, np.full(u.size, lam))
        assert k.mean() == pytest.approx(lam, rel=0.02)
        assert k.var() == pytest.approx(lam, rel=0.1)
    # nearest neighbours: exact against brute force, uniform, clustered (catalyst particles on
    # their supports) and with isolated points far from everything
    rng = np.random.default_rng(3)
    k = rng.integers(0, 20, 2000)
    clouds = (
        (rng.uniform(0, 1, 500), rng.uniform(0, 1, 500)),
        (rng.uniform(0, 1, 20)[k] + rng.normal(0, 1e-3, 2000),
         rng.uniform(0, 1, 20)[k] + rng.normal(0, 1e-3, 2000)),
        (np.r_[rng.normal(0, 1e-3, 300), 40.0, -70.0], np.r_[rng.normal(0, 1e-3, 300), 3.0, 9.0]),
    )  # fmt: skip
    for px, py in clouds:
        q = np.r_[np.arange(0, px.size, 7), px.size - 1]
        for hint in (1e-4, 0.05, 10.0):
            d = P.nearest(px, py, q, hint)
            dd = np.hypot(px[q, None] - px[None, :], py[q, None] - py[None, :])
            dd[np.arange(q.size), q] = np.inf
            np.testing.assert_array_equal(d, dd.min(axis=1))
    # the noise at points is the texture's field at pixel centres
    from autoacem_scene import texture

    g = Grid(32, 32, 0.3e-6, 1e-4, -2e-4, 0.7)
    field = texture.value_noise(g, 99, 2e-6)
    jj, ii = np.meshgrid(np.arange(32) + 0.5, np.arange(32) + 0.5)
    x, y = g.pixel_to_world(jj, ii)
    np.testing.assert_allclose(P.noise_at(x, y, 99, 2e-6), field, atol=2e-5)


# ---------------------------------------------------------------------------------------------
# drying over holes and supports
# ---------------------------------------------------------------------------------------------


def test_isolated_particles_avoid_holes_unless_held_or_kept() -> None:
    spec = dict(PLAIN, support="holey", holes="regular", hole_diameter_um=2.0,
                hole_pitch_um=4.0, hole_keep_fraction=0.0, hole_capture_fraction=0.0,
                hole_hold_fraction=1.0, particle_coverage=0.05)  # fmt: skip
    w = ParticlesOnFilm(3, spec)
    c = _open_centre(w)
    mm = w.render(Grid(256, 256, 40e-9, *c))
    parts = [i for i in mm.instances if i.cls == "particle" and not i.attrs.get("crowd")]
    assert len(parts) > 100
    over = [p for p in parts if p.attrs["over_hole"]]
    # only particles reaching a rim stay over a hole: their centres lie within a radius of it
    for p in over:
        d = p.attrs["diameter_nm"] * 1e-9
        j, i = p.pixels % 256 + 0.5, p.pixels // 256 + 0.5
        x, y = mm.grid.pixel_to_world(j.mean(), i.mean())
        sup = w.support_at(np.array([x]), np.array([y]))
        assert sup["depth"][0] <= d + 80e-9
    # with every object kept, particles fill the holes as the support
    w2 = ParticlesOnFilm(3, dict(spec, hole_keep_fraction=1.0))
    m2 = w2.render(Grid(256, 256, 40e-9, *c))
    n2 = sum(i.attrs.get("over_hole", 0) for i in m2.instances if i.cls == "particle")
    assert n2 > 4 * max(len(over), 1)


def test_capture_draws_particles_to_the_rims() -> None:
    spec = dict(PLAIN, support="holey", holes="regular", hole_diameter_um=2.0,
                hole_pitch_um=4.0, hole_keep_fraction=0.0, hole_capture_fraction=1.0,
                hole_capture_um=0.6, particle_coverage=0.05)  # fmt: skip
    w = ParticlesOnFilm(3, spec)
    c = _open_centre(w)
    pts = []
    for inst in w.render(Grid(256, 256, 40e-9, *c)).instances:
        if inst.cls == "particle":
            j, i = inst.pixels % 256 + 0.5, inst.pixels // 256 + 0.5
            pts.append([float(v) for v in Grid(256, 256, 40e-9, *c).pixel_to_world(
                j.mean(), i.mean())])  # fmt: skip
    pts = np.array(pts)
    sup = w.support_at(pts[:, 0], pts[:, 1])
    # the rims (within 150 nm outside a hole) hold more particles than their area's share
    a = 4.0e-6
    ca, sa = math.cos(w.base.hole_angle), math.sin(w.base.hole_angle)
    dx, dy = pts[:, 0] - w.base.hole_origin[0], pts[:, 1] - w.base.hole_origin[1]
    uu, vv = (ca * dx + sa * dy) / a, (-sa * dx + ca * dy) / a
    dist = np.hypot(uu - np.round(uu), vv - np.round(vv)) * a
    rim = (dist > 1.0e-6) & (dist < 1.15e-6)
    rim_share = (math.pi * (1.15**2 - 1.0**2)) / 16.0
    assert rim.mean() > 1.5 * rim_share
    # none left in a hole but those held at its rim (centres a radius in, read to a pixel)
    assert sup["depth"].max() < 60e-9


def test_ultrathin_film_holds_particles_over_the_openings() -> None:
    w = ParticlesOnFilm(6, dict(PLAIN, support="lacey", ultrathin_nm=3.0,
                                ultrathin_missing_fraction=0.0,
                                hole_keep_fraction=0.0, hole_capture_fraction=0.0))  # fmt: skip
    c = _open_centre(w)
    mm = w.render(Grid(256, 256, 40e-9, *c))
    parts = [i for i in mm.instances if i.cls == "particle" and not i.attrs.get("crowd")]
    on_film = sum(p.attrs["on_ultrathin"] for p in parts)
    assert on_film > 0.5 * len(parts)
    # the film itself: 3 nm of a-C between the strands
    assert "a-C" in mm.amounts and np.percentile(mm.amounts["a-C"], 10) > 2.5


def test_empty_squares_and_broken_support_hold_nothing() -> None:
    w = ParticlesOnFilm(2, dict(PLAIN, square_empty_fraction=1.0))
    mm = w.render(Grid(128, 128, 0.3e-6, *_open_centre(w)))
    assert _compact_mass(mm, w.compact_phases) == 0.0
    w = ParticlesOnFilm(4, dict(PLAIN, square_broken_fraction=1.0, particle_coverage=0.1))
    pts = []
    for k in range(3):
        c = _open_centre(w, (k * 100e-6, 0.0))
        g = Grid(128, 128, 0.5e-6, *c)
        mm = w.render(g)
        broken = np.zeros(g.nx * g.ny, dtype=bool)
        for inst in mm.instances:
            if inst.cls == "support_broken":
                broken[inst.pixels[inst.weights > 0.99]] = True
        au = mm.amounts.get("Au", np.zeros(g.shape)).ravel()
        if broken.any():
            pts.append(float(au[broken].mean()) / max(float(au[~broken].mean()), 1e-30))
    assert pts and max(pts) < 0.05


# ---------------------------------------------------------------------------------------------
# drying's rules in expectation, thick matter, crowds, rims, grid-scale deposits
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {"support": "holey", "holes": "random"},
        {"support": "holey", "holes": "random", "hole_hold_fraction": 0.0, "hole_keep_fraction": 0.1},
        {"support": "holey", "holes": "random", "hole_capture_fraction": 0.0},
        {"support": "holey", "holes": "regular", "hole_diameter_um": 1.2, "hole_pitch_um": 2.5,
             "hole_capture_fraction": 1.0, "hole_capture_um": 0.3},
        {"support": "lacey", "hole_capture_um": 1.0, "hole_capture_fraction": 1.0},
    ],
)  # fmt: skip
def test_availability_is_what_the_exact_rules_keep(extra: dict) -> None:
    """``availability`` (the field's and the far views' rule) is the share of objects the
    exact rules keep (hold, keep, capture over the measured openings), size by size."""
    from autoacem_scene.worlds import particles_on_film as pof

    w = ParticlesOnFilm(5, dict(PLAIN, square_broken_fraction=0.0, **extra))
    g = Grid(64, 64, 2e-6 / 64, 0.0, 0.0)
    r = pof._Render(w, g)
    r.run()
    rng = np.random.default_rng(0)
    n = 60000
    # far from any one hole's luck: points spread over 0.4 mm
    x, y = rng.uniform(-2e-4, 2e-4, n), rng.uniform(-2e-4, 2e-4, n)
    h = rng.integers(1, 2**62, n).astype(np.uint64)
    for rho in (5e-9, 150e-9, 600e-9):
        kept, *_ = r._settle_exact(x, y, np.full(n, rho), h)
        assert kept.mean() == pytest.approx(float(w.availability(rho)), abs=0.02), rho


@pytest.mark.parametrize(
    "extra",
    [{"support": "holey"}, {"support": "holey", "holes": "regular", "hole_diameter_um": 2.0,
                                 "hole_pitch_um": 4.0},
     {"support": "lacey", "hole_capture_um": 1.0, "hole_capture_fraction": 1.0}],
)  # fmt: skip
def test_the_field_keeps_the_objects_mass_over_holes(extra: dict) -> None:
    """On holey and lacey supports too, a wide view's field holds what a sharp view of the
    same place draws, and leaves the openings empty but for what stays suspended."""
    w = ParticlesOnFilm(8, dict(PLAIN, particle_diameter_nm=8.0, particle_coverage=0.05,
                                **extra))  # fmt: skip
    c = _open_centre(w)
    ms = []
    for n in (64, 1024):
        mm = w.render(Grid(n, n, 40e-6 / n, *c))
        ms.append(_compact_mass(mm, w.compact_phases) * (40e-6 / n) ** 2)
    assert ms[0] == pytest.approx(ms[1], rel=0.03)
    # a sharp view: hole pixels hold a few percent of the support's density, rims more
    g = Grid(256, 256, 8e-9, *c)
    mm = w.render(g)
    hole = np.zeros(g.nx * g.ny)
    for inst in mm.instances:
        if inst.cls == "hole":
            hole[inst.pixels] = np.abs(inst.weights)
    au = mm.amounts["Au"].ravel()
    if np.any(hole > 0.99) and np.any(hole < 0.01):
        assert au[hole > 0.99].mean() < 0.2 * au[hole < 0.01].mean()


def test_rims_are_decorated_at_every_level_of_detail() -> None:
    """Captured particles sit at the rims whether drawn one by one or as a field."""
    spec = dict(PLAIN, support="holey", holes="regular", hole_diameter_um=2.0, hole_pitch_um=4.0,
                particle_diameter_nm=8.0, particle_coverage=0.05, hole_capture_fraction=1.0,
                hole_capture_um=0.5, hole_keep_fraction=0.0)  # fmt: skip
    w = ParticlesOnFilm(3, spec)
    c = _open_centre(w)
    for n in (512, 128):
        g = Grid(n, n, 8e-6 / n, *c)
        mm = w.render(g)
        jj, ii = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
        x, y = g.pixel_to_world(jj.ravel(), ii.ravel())
        sup = w.support_at(x, y)
        au = mm.amounts["Au"].ravel()
        rim = (sup["signed"] < 0.0) & (sup["signed"] > -max(150e-9, 1.5 * g.pixel_m))
        far = sup["signed"] < -0.8e-6
        assert au[rim].mean() > 1.5 * au[far].mean(), n
        assert au[sup["depth"] > 0.6e-6].mean() < 0.1 * au[far].mean(), n


def test_broken_support_keeps_nothing_even_when_holes_keep() -> None:
    w = ParticlesOnFilm(4, dict(PLAIN, square_broken_fraction=1.0, particle_coverage=0.1,
                                support="holey", hole_keep_fraction=0.5))  # fmt: skip
    rng = np.random.default_rng(1)
    i, j = w.cell_of(0.0, 0.0)
    x0, y0, x1, y1 = w.open_box(int(i[0]), int(j[0]))
    x, y = rng.uniform(x0, x1, 4000), rng.uniform(y0, y1, 4000)
    broken = w._broken_at(x, y)
    assert broken.any()
    from autoacem_scene.worlds import particles_on_film as pof

    r = pof._Render(w, Grid(16, 16, 1e-6, 0.5 * (x0 + x1), 0.5 * (y0 + y1)))
    r.run()
    kept, *_ = r._settle_exact(x, y, np.full(x.size, 10e-9), np.arange(1, x.size + 1,
                                                                       dtype=np.uint64))
    assert not np.any(kept[broken])
    assert kept[~broken].mean() > 0.5


def test_thick_matter_is_opaque() -> None:
    """A dust grain microns thick stops the beam (opaque, its amount gone) beyond
    ``opaque_ug_cm2``; thin particles stay as they are."""
    spec = dict(PLAIN, dust_per_mm2=3000.0, fibre_fraction=0.0, dust_size_um=(5.0, 10.0),
                dust_flatness=(0.4, 0.6))  # fmt: skip
    for seed in range(6):
        w = ParticlesOnFilm(seed, spec)
        g = Grid(128, 128, 40e-6 / 128, *_open_centre(w))
        mm = w.render(g)
        if mm.opaque.max() > 0.5:
            break
    else:
        pytest.fail("no dust grain in view")
    w2 = ParticlesOnFilm(seed, dict(spec, opaque_ug_cm2=1e9))
    mm2 = w2.render(g)
    thick = mm2.amounts["SiO2"].ravel() / np.maximum(mm2.footprints[0].coverage.max(), 1e-9)
    core = np.flatnonzero(mm.opaque.ravel() > 0.9)
    assert core.size and np.all(mm2.opaque.ravel()[core] < 0.5)  # the dust made them opaque
    # mass thickness beyond the fade's start is the only matter taken
    m0 = w.spec.opaque_fade_start * w.spec.opaque_ug_cm2
    fp = mm2.footprints[0]
    t = np.zeros(g.nx * g.ny)
    t[fp.pixels] = fp.amounts["SiO2"] / fp.coverage * 0.1 * w.rho("SiO2")
    untouched = t < 0.9 * m0
    np.testing.assert_allclose(mm.amounts["SiO2"].ravel()[untouched],
                               mm2.amounts["SiO2"].ravel()[untouched], rtol=1e-5, atol=1e-6)
    assert thick.size and float(mm.opaque.max()) <= 1.0


def test_unlabelled_particle_matter_is_a_crowd() -> None:
    """A field's particles, and those beyond the label caps, are one crowd instance."""
    w = ParticlesOnFilm(8, dict(PLAIN, particle_diameter_nm=8.0, particle_coverage=0.05))
    g = Grid(128, 128, 20e-6 / 128, *_open_centre(w))
    mm = w.render(g)
    crowd = [i for i in mm.instances if i.cls == "particle" and i.attrs.get("crowd")]
    assert len(crowd) == 1 and crowd[0].attrs["crowd"] == 1
    fp = mm.footprints[0]
    covered = np.zeros(g.nx * g.ny, dtype=bool)
    for inst in mm.instances:
        if inst.cls in ("particle", "aggregate"):
            covered[inst.pixels[inst.weights > 0.01]] = True
    heavy = fp.pixels[fp.coverage > 0.05]
    assert covered[heavy].mean() > 0.95


def test_rim_particles_carry_their_overhang() -> None:
    spec = dict(PLAIN, support="holey", holes="regular", hole_diameter_um=2.0, hole_pitch_um=4.0,
                particle_diameter_nm=40.0, particle_coverage=0.05, hole_capture_fraction=1.0,
                hole_capture_um=0.6, hole_keep_fraction=0.0, hole_rim_offset=(0.1, 0.5))  # fmt: skip
    w = ParticlesOnFilm(3, spec)
    mm = w.render(Grid(256, 256, 30e-9, *_open_centre(w)))
    parts = [i.attrs for i in mm.instances if i.cls == "particle" and not i.attrs.get("crowd")]
    at = [a for a in parts if a["at_rim"]]
    assert len(at) > 5
    assert all(0.0 <= a["overhang_fraction"] <= 1.0 for a in parts)
    assert all(0.0 < a["overhang_fraction"] < 1.0 for a in at)
    assert np.mean([a["overhang_fraction"] for a in at]) > 0.15
    assert all(a["overhang_fraction"] == 0.0 for a in parts if not a["at_rim"]
               and not a["over_hole"])  # fmt: skip


def test_lone_particles_have_the_full_size_spread() -> None:
    """An isolated particle's diameter is log-normal with ``particle_sigma`` about the
    median, whatever share of the variance an aggregate's particles have in common."""
    for corr in (0.0, 1.0):
        w = ParticlesOnFilm(9, dict(PLAIN, particle_sigma=0.3, particle_size_correlation=corr))
        d = []
        for k in range(4):
            mm = w.render(Grid(256, 256, 2e-6 / 256, *_open_centre(w, (k * 30e-6, 0.0))))
            d += [i.attrs["diameter_nm"] for i in mm.instances
                  if i.cls == "particle" and not i.attrs.get("crowd")]  # fmt: skip
        d = np.log(np.array(d))
        assert d.size > 300
        assert np.std(d) == pytest.approx(0.3, rel=0.12), corr
        assert math.exp(np.median(d)) == pytest.approx(20.0, rel=0.06), corr


def test_coverage_counts_the_shapes_projected_area() -> None:
    """``particle_coverage`` is projected area whatever the shapes: flat plates and
    fragments cover more per volume, so fewer are drawn."""
    for shape in ("sphere", "plate"):
        spec = dict(PLAIN, **{f"shape_{n}": float(n == shape) for n in P.SHAPES},
                    particle_coverage=0.03)  # fmt: skip
        w = ParticlesOnFilm(9, spec)
        cov = []
        for k in range(4):
            mm = w.render(Grid(256, 256, 1.5e-6 / 256, *_open_centre(w, (k * 30e-6, 0.0))))
            cov.append(float(mm.footprints[0].coverage.sum()) / 256**2)
        assert np.mean(cov) == pytest.approx(1.0 - math.exp(-0.03), rel=0.15), shape


def test_labelled_sizes_are_sizes_not_bounds() -> None:
    w = ParticlesOnFilm(5, RICH)
    mm = w.render(Grid(256, 256, 4e-6 / 256, *_open_centre(w, (20e-6, 20e-6))))
    aggs = [i for i in mm.instances if i.cls == "aggregate"]
    assert aggs
    for a in aggs:
        if "reach_nm" in a.attrs:
            assert a.attrs["diameter_nm"] < a.attrs["reach_nm"] * 2.0
            assert a.attrs["diameter_nm"] == pytest.approx(
                2.0 * math.sqrt(5.0 / 3.0) * a.attrs["rg_nm"], rel=1e-6)


def test_bars_and_neighbouring_squares_shape_the_deposit() -> None:
    w = ParticlesOnFilm(2, dict(PLAIN, bar_enrichment=3.0, bar_enrichment_um=4.0))
    i, j = w.cell_of(0.0, 0.0)
    x0, y0, x1, y1 = w.open_box(int(i[0]), int(j[0]))
    yy = 0.5 * (y0 + y1)
    near = w.density_at(x0 + 1e-6, yy)[0]
    mid = w.density_at(0.5 * (x0 + x1), yy)[0]
    assert near > 2.0 * mid
    # the square's mean is what it would be without the bars
    gx, gy = np.meshgrid(np.linspace(x0, x1, 401)[:-1] + 0.5 * (x1 - x0) / 400,
                         np.linspace(y0, y1, 401)[:-1] + 0.5 * (y1 - y0) / 400)  # fmt: skip
    flat = ParticlesOnFilm(2, dict(PLAIN, bar_enrichment=0.0))
    assert w.density_at(gx.ravel(), gy.ravel()).mean() == pytest.approx(
        flat.density_at(gx.ravel(), gy.ravel()).mean(), rel=0.02)
    # squares near each other alike when the variance is all smooth
    def q_of(share: float) -> tuple[np.ndarray, np.ndarray]:
        ww = ParticlesOnFilm(4, dict(PLAIN, square_density_sigma=1.0,
                                     square_density_corr_share=share,
                                     square_density_corr_um=1500.0))  # fmt: skip
        ii, jj = np.meshgrid(np.arange(-8, 8), np.arange(-8, 8))
        q = ww.cell_factors(ii.ravel(), jj.ravel())["q"].reshape(16, 16)
        return np.log(q[:, :-1]), np.log(q[:, 1:])

    a, b = q_of(1.0)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.8
    a, b = q_of(0.0)
    assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.3


def test_the_thinning_bounds_hold_the_gradient_at_a_square_s_corners() -> None:
    """Objects drawn one by one are thinned from a bound of the deposit factor F; where F
    exceeded it they were capped (too sparse), while the per-pixel field holds the full F.
    The gradient term reaches 1 + g (|cos| + |sin|) at a square's corners, where the bars
    peak too: the small-tile bound, the
    world's (wide tiles) and the sheets' (``_sheets.tile_bound``) hold F everywhere."""
    from autoacem_scene.worlds.particles_on_film import _Render

    spec = dict(PLAIN, square_gradient=1.0, bar_enrichment=2.0, bar_enrichment_um=4.0,
                square_density_sigma=0.3, sheet_coverage=0.05)  # fmt: skip
    worst = []
    for seed in range(4):
        w = ParticlesOnFilm(seed, spec)
        r = _Render(w, Grid(64, 64, 1e-6))
        i0, j0 = w.cell_of(0.0, 0.0)
        for di, dj in itertools.product(range(-2, 3), range(-2, 3)):
            x0, y0, x1, y1 = w.open_box(int(i0[0]) + di, int(j0[0]) + dj)
            # points up to a corner (the last a nanometre from it)
            t = np.concatenate([np.linspace(0.0, 1.0, 41)[1:-1], [1e-9 / (x1 - x0)],
                                [1.0 - 1e-9 / (x1 - x0)]])  # fmt: skip
            gx, gy = np.meshgrid(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            x, y = gx.ravel(), gy.ravel()
            f = w._factor(x, y, with_patch=False)
            if not np.any(f > 0.0):
                continue
            e = 1e-10
            small = r._bound(x - e, y - e, x + e, y + e, "all")
            wide = np.full(x.size, w._factor_max())
            sheets = w.sheets.tile_bound(r, x - e, y - e, np.full(x.size, 2 * e))
            for b in (small, wide, sheets):
                worst.append(float(np.max(f / b)))
    assert max(worst) <= 1.0 + 1e-9, max(worst)


def test_islands_are_their_own_class_and_hold_their_vacancies() -> None:
    """An island is its own class, and holds (1 - vacancy) of a full lattice's particles,
    as a layer at survey and particle by particle when they are resolved."""
    spec = dict(PLAIN, island_per_100um2=2.0, island_area_um2=(0.2, 0.5),
                particle_coverage=0.0001, particle_diameter_nm=8.0)  # fmt: skip
    w = ParticlesOnFilm(3, spec)
    g = Grid(256, 256, 20e-6 / 256, *_open_centre(w))
    isl = [i for i in w.render(g).instances if i.cls == "island"]
    assert isl
    big = max(isl, key=lambda i: i.attrs["area_um2"])
    j, i = big.pixels % g.nx + 0.5, big.pixels // g.nx + 0.5
    on_it = tuple(float(v) for v in g.pixel_to_world(np.mean(j), np.mean(i)))
    for view in (g, Grid(512, 512, 1e-6 / 512, *on_it)):  # a layer, then particle by particle
        masses = []
        for vac in (0.0, 0.5):
            w = ParticlesOnFilm(3, dict(spec, island_vacancy=vac, particle_coverage=0.0))
            masses.append(_compact_mass(w.render(view), w.compact_phases))
        assert masses[0] > 0
        assert masses[1] == pytest.approx(0.5 * masses[0], rel=0.15), view.pixel_m


def test_the_ultrathin_film_and_its_openings() -> None:
    """The ultrathin film per pixel is what ``support_at`` says (torn edges included), and
    its openings are instances: film spans (support_aC, kind ultrathin) and bare ones."""
    from autoacem_scene.worlds import particles_on_film as pof

    w = ParticlesOnFilm(4, dict(PLAIN, support="lacey", ultrathin_nm=3.0,
                                ultrathin_missing_fraction=0.4, lacey_break_fraction=0.35))  # fmt: skip
    g = Grid(256, 256, 10e-6 / 256, *_open_centre(w), 0.3)
    r = pof._Render(w, g)
    mm = r.run()
    jj, ii = np.meshgrid(np.arange(256) + 0.5, np.arange(256) + 0.5)
    x, y = g.pixel_to_world(jj.ravel(), ii.ravel())
    sup = w._support_raw(x, y)
    opening = ~sup["strand"] & r.in_cell
    agree = (r.ultra_px > 0.5) == sup["ultrathin"]
    assert agree[opening].mean() > 0.998
    kinds = {(i.cls, i.attrs.get("kind")) for i in mm.instances}
    assert ("support_aC", "ultrathin") in kinds and ("hole", "lacey_opening") in kinds
    # a missing film's edge across an opening is torn, not a straight cut: torn pixels exist
    _e, _half, present, _, _, c1, c2 = w._lacey_at(x, y)
    torn = opening & ~present & (w.film_of(*c1) != w.film_of(*c2))
    assert torn.any()
    strays = sup["ultrathin"][torn] != w.film_of(c1[0][torn], c1[1][torn])
    assert 0.0 < strays.mean() < 0.5  # some of an opening takes its neighbour's state
    w0 = ParticlesOnFilm(4, dict(w.spec.to_dict(), ultrathin_tear_roughness=0.0))
    s0 = w0._support_raw(x[torn], y[torn])
    assert not np.any(s0["ultrathin"] != w.film_of(c1[0][torn], c1[1][torn]))


def test_residue_rests_on_the_support() -> None:
    w = ParticlesOnFilm(3, dict(PLAIN, support="holey", holes="regular", hole_diameter_um=2.0,
                                hole_pitch_um=4.0, residue_film_nm=1.0))  # fmt: skip
    g = Grid(128, 128, 8e-6 / 128, *_open_centre(w))
    mm = w.render(g)
    hole = np.zeros(g.nx * g.ny)
    for inst in mm.instances:
        if inst.cls == "hole":
            hole[inst.pixels] = np.abs(inst.weights)
    hc = mm.amounts["hydrocarbon"].ravel()
    assert hc[hole > 0.99].max() < 0.01 * hc[hole < 0.01].mean()
    w2 = ParticlesOnFilm(3, dict(w.spec.to_dict(), residue_hole_span=0.5))
    hc2 = w2.render(g).amounts["hydrocarbon"].ravel()
    assert hc2[hole > 0.99].mean() == pytest.approx(0.5 * hc2[hole < 0.01].mean(), rel=0.1)


def test_residue_film_follows_drops_and_patches() -> None:
    from autoacem_scene.worlds import particles_on_film as pof

    w = ParticlesOnFilm(5, dict(PLAIN, residue_film_nm=1.0, patch_sparse_fraction=0.5,
                                patch_sparse_level=0.1, patch_um=4.0, patch_roughness=0.7))  # fmt: skip
    g = Grid(128, 128, 30e-6 / 128, *_open_centre(w))
    mm = w.render(g)
    jj, ii = np.meshgrid(np.arange(128) + 0.5, np.arange(128) + 0.5)
    x, y = g.pixel_to_world(jj.ravel(), ii.ravel())
    lvl = w.patch_level(x, y)
    hc = mm.amounts["hydrocarbon"].ravel()
    assert np.corrcoef(lvl, hc)[0, 1] > 0.95
    # the field's patch factor per pixel is the world's at the pixel centres (every octave)
    r = pof._Render(w, g)
    r.run()
    assert np.corrcoef(r._patch_px(), lvl)[0, 1] > 0.98
    rough0 = ParticlesOnFilm(5, dict(w.spec.to_dict(), patch_roughness=0.0)).patch_level(x, y)
    assert np.corrcoef(rough0, lvl)[0, 1] < 0.99


def test_drop_profile_parameters() -> None:
    w = ParticlesOnFilm(1, dict(PLAIN, drop_count=1, drop_radius_um=(1000.0, 1000.0),
                                drop_offset_um=0.0, coffee_ring_strength=0.0,
                                drop_centre_level=2.5, square_density_sigma=0.0))  # fmt: skip
    cx, cy = float(w.drop_x[0]), float(w.drop_y[0])
    assert w.drop_level(np.array([cx]), np.array([cy]))[0] == pytest.approx(2.5)
    assert w.drop_level(np.array([cx + 999e-6]), np.array([cy]))[0] == pytest.approx(1.0,
                                                                                    rel=0.01)


def test_salt_crystallises_only_in_its_squares() -> None:
    for frac, want in ((0.0, False), (1.0, True)):
        w = ParticlesOnFilm(2, dict(PLAIN, particle_coverage=0.0001, salt_per_100um2=20.0,
                                    salt_square_fraction=frac))  # fmt: skip
        mm = w.render(Grid(128, 128, 30e-6 / 128, *_open_centre(w)))
        assert ("NaCl" in mm.amounts) == want


def test_catalyst_particles_have_their_size() -> None:
    w = ParticlesOnFilm(9, dict(PLAIN, material="carbon_black", particle_diameter_nm=40.0,
                                catalyst_material="Pt", catalyst_loading_wt=0.2,
                                catalyst_diameter_nm=3.0, catalyst_sigma=0.4,
                                particle_coverage=0.1))  # fmt: skip
    mm = w.render(Grid(256, 256, 0.3e-6 / 256, *_open_centre(w)))
    d = [i.attrs["diameter_nm"] for i in mm.instances if i.attrs.get("kind") == "catalyst"]
    # every catalyst particle in view labelled (well under the cap): an unbiased median
    assert 50 < len(d) < 600
    assert np.median(d) == pytest.approx(3.0, rel=0.15)
    mm = w.render(Grid(256, 256, 1.2e-6 / 256, *_open_centre(w)))
    pt = float(mm.amounts["Pt"].astype(np.float64).sum()) * w.rho("Pt")
    cb = float(mm.amounts["carbon_black"].astype(np.float64).sum()) * w.rho("carbon_black")
    assert pt / (pt + cb) == pytest.approx(0.2, rel=0.1)


def test_shells_hold_their_share_at_every_level_of_detail() -> None:
    spec = dict(PLAIN, shell_material="SiO2", shell_fraction=1.0, shell_nm=(2.0, 4.0),
                particle_diameter_nm=15.0, particle_sigma=0.4, aggregate_particles_median=8.0,
                aggregate_particles_sigma=0.5)  # fmt: skip
    w = ParticlesOnFilm(6, spec)
    c = _open_centre(w)
    shares = []
    for n in (32, 512):
        mm = w.render(Grid(n, n, 6e-6 / n, *c))
        si = float(mm.amounts["SiO2"].astype(np.float64).sum())
        au = float(mm.amounts["Au"].astype(np.float64).sum())
        shares.append(si / (si + au))
    assert shares[0] == pytest.approx(shares[1], rel=0.05)
    assert shares[0] == pytest.approx(w.shell_share, rel=0.08)


def test_lacey_strands_have_their_own_thickness() -> None:
    w = ParticlesOnFilm(3, dict(PLAIN, support="lacey", lacey_nm=45.0, support_nm=10.0,
                                support_thickness_cv=0.0, support_mottle_cv=0.0))  # fmt: skip
    assert w.spec.base_spec().support_nm == 45.0
    g = Grid(256, 256, 4e-6 / 256, *_open_centre(w))
    mm = w.render(g)
    ac = mm.amounts["a-C"].ravel()
    strand = np.zeros(g.nx * g.ny)
    for inst in mm.instances:
        if inst.cls == "support_aC":
            strand[inst.pixels] = inst.weights
    assert np.median(ac[strand > 0.99]) == pytest.approx(45.0, rel=0.05)


def test_upsample_keeps_the_in_view_total() -> None:
    from autoacem_scene.worlds.particles_on_film import _upsample

    rng = np.random.default_rng(2)
    c = rng.uniform(0, 1, (9, 7)) ** 4
    out = _upsample(c, 4, 33, 26)
    ref = c[np.arange(33) // 4][:, np.arange(26) // 4]
    assert out.sum() == pytest.approx(ref.sum(), rel=1e-12)


def test_a_deep_stack_keeps_its_mass_on_the_coarse_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Particles stacked many views deep are stamped on a coarser grid: the same mass, the
    same place, no crash however large the particles are against the view."""
    from autoacem_scene.worlds import particles_on_film as pof

    spec = dict(PLAIN, particle_diameter_nm=60.0, particle_coverage=0.5, shape_sphere=0.5,
                shape_plate=0.5, plate_aspect=(5.0, 20.0))  # fmt: skip
    w = ParticlesOnFilm(1, spec)
    g = Grid(256, 256, 1e-6 / 256, *_open_centre(w))
    full = w.render(g)
    monkeypatch.setattr(pof, "_MAX_STAMP_AREA", 0.05)
    cut = w.render(g)
    a, b = _compact_mass(full, w.compact_phases), _compact_mass(cut, w.compact_phases)
    assert b == pytest.approx(a, rel=5e-3)  # coarse pixels straddling the view's edge
    ka = _block_mean(full.amounts["Au"].astype(np.float64), 16)
    kb = _block_mean(cut.amounts["Au"].astype(np.float64), 16)
    assert np.corrcoef(ka.ravel(), kb.ravel())[0, 1] > 0.9
    # a dense ring at a 1 um view, particles larger than it: within the priors, no crash
    w2 = ParticlesOnFilm(3, dict(spec, particle_diameter_nm=500.0, drop_count=1,
                                 drop_radius_um=(600.0, 600.0), drop_offset_um=0.0,
                                 coffee_ring_strength=10.0, coffee_ring_width_um=(10.0, 10.0)))  # fmt: skip
    r = float(w2.drop_r[0]) - 0.3 * float(w2.drop_w[0])
    w2.render(Grid(256, 256, 1e-6 / 256, float(w2.drop_x[0]) + r, float(w2.drop_y[0]), 0.2))


def test_tree_culling_never_drops_what_reaches_the_view() -> None:
    w = ParticlesOnFilm(5, {"particle_sigma": 0.6, "particle_size_correlation": 0.0,
                            "aggregate_particles_median": 30, "aggregate_particles_sigma": 1.5,
                            "aggregate_df": 1.6})  # fmt: skip
    s = w.spec
    rng = np.random.default_rng(1)
    n_, d_a, mass = w.agg_split(rng.normal(size=300), rng.normal(size=300))
    split = 3.0 * w.sig_dw / np.sqrt(np.log2(np.maximum(n_, 2.0)))
    h = np.arange(300, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(17)

    def leaf(v: np.ndarray, r: np.ndarray) -> np.ndarray:
        return w.particle_reach(v)

    full = P.expand(np.zeros(300), np.zeros(300), n_, mass, h, d_a / 2, s.aggregate_df,
                    s.aggregate_kf, split, 0.0, None, leaf)  # fmt: skip
    far = np.hypot(full.x, full.y) + leaf(full.vol, None)
    bound = w.agg_reach(n_, d_a)[full.root]
    assert np.all(far <= bound * (1 + 1e-9))


def test_validation_bounds_rates_and_new_fields() -> None:
    for bad in ({"salt_per_100um2": 1e4}, {"dust_per_mm2": 1e6}, {"drop_centre_level": 100.0},
                {"opaque_fade_start": 1.0}, {"square_density_corr_share": 1.5},
                {"support": "ultrathin"}, {"hole_rim_offset": (0.0, 0.5)},
                {"support_mottle_um": 1e-9}, {"fragment_bevel": 0.0}):  # fmt: skip
        with pytest.raises(ValueError):
            ParticlesOnFilmSpec.from_dict(bad)
    s = ParticlesOnFilmSpec.from_dict({"support": "holey", "ultrathin_nm": 3.0})
    assert not s.ultrathin  # only a lacey net carries the ultrathin film
    assert ParticlesOnFilmSpec.from_dict({"support": "lacey", "ultrathin_nm": 3.0}).ultrathin


def test_large_random_holes_are_found_whatever_else_is_asked() -> None:
    w = ParticlesOnFilm(2, dict(PLAIN, support="holey", hole_diameter_um=10.0, hole_pitch_um=12.0,
                                hole_diameter_cv=1.0, hole_open_fraction=0.4))  # fmt: skip
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-3e-4, 3e-4, 200), rng.uniform(-3e-4, 3e-4, 200)
    alone = np.array([w._random_holes_at(x[k:k + 1], y[k:k + 1])[0][0] for k in range(200)])
    together = w._random_holes_at(x, y)[0]
    np.testing.assert_array_equal(alone, together)


# ---------------------------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_render_cost_at_512() -> None:
    """Warm, one core, the default sample at 1 um, 20 um, 200 um and 3 mm, in a square of
    typical density and in the densest (its coffee ring at the highest square factor)."""
    w = ParticlesOnFilm(5)
    boxes, wts = w.placement_boxes(), w.placement_weights()
    centres = {"typical": np.argsort(wts)[wts.size // 2], "densest": int(np.argmax(wts))}
    report = []
    clock = Clock()
    for label, k in centres.items():
        c = (0.5 * (boxes[k, 0] + boxes[k, 2]), 0.5 * (boxes[k, 1] + boxes[k, 3]))
        for fov in (1e-6, 20e-6, 200e-6, 3e-3):
            g = Grid(512, 512, fov / 512, *(c if fov < 1e-3 else (0.0, 0.0)), 0.3)
            w.render(g)
            report.append((label, fov, min(clock.time(w.render, g) for _ in range(3))))
    for label, fov, dt in report:
        print(f"{label:8s} {fov * 1e6:7.0f} um: {dt * 1e3:6.1f} ms")
    worst = 1e3 * max(dt for _, _, dt in report)
    clock.check(worst, 110.0, "particles_on_film default, slowest view (best of 3)")
