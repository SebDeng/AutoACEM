"""TMD morphologies of the films world (worlds/_tmd.py).

CVD domains, heterostacks, exfoliated
stacks, torn holes and coats. These tests hold it to: at the defaults the world is the one
before (no new draw, no new instance); a view is a
pure function of the seed and two views of one world agree, rotated, mirrored and at other
pixel sizes; the film's mass is what the geometry says.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_scene.types import Grid, MaterialMap
from autoacem_scene.worlds import _tmd
from autoacem_scene.worlds import films_on_grid as fog
from autoacem_scene.worlds._common import _clip_poly, _Plane, _verts
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid, FilmsOnGridSpec

UM = 1e-6

#: Every film feature off: a test switches on what it looks at.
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
    "association_scale": 0.0,
}
DOMAINS = {
    "film_extent": "domains",
    "domain_size_um": [6.0, 12.0],
    "domain_coverage": 0.6,
    "domain_truncated_fraction": 0.5,
    "domain_bilayer_fraction": 0.7,
    "domain_bilayer_ratio": [0.1, 0.2],
    "domain_multilayer_fraction": 0.3,
    "domain_overlap_fraction": 0.5,
}
#: The films world's simple chip carrier as one 400 um window: no bars in a view inside it.
WINDOW = {
    "carrier": "chip",
    "chip_windows": 1,
    "chip_window_um": 400.0,
    "chip_window_pitch_um": 500.0,
}


def _same(a: MaterialMap, b: MaterialMap) -> None:
    assert sorted(a.amounts) == sorted(b.amounts)
    for k in a.amounts:
        np.testing.assert_array_equal(a.amounts[k], b.amounts[k])
    np.testing.assert_array_equal(a.opaque, b.opaque)
    assert [(i.id, i.parent_id, i.cls, i.attrs) for i in a.instances] == [
        (i.id, i.parent_id, i.cls, i.attrs) for i in b.instances
    ]


# ---------------------------------------------------------------------------------------------
# the defaults are the world as it was
# ---------------------------------------------------------------------------------------------


def test_the_new_fields_are_neutral_at_their_defaults() -> None:
    s = FilmsOnGridSpec()
    assert not _tmd.active(s)
    assert fog.TMD_FIELDS[0] == "frame_phase" and "overlayer_mottle_um" in fog.TMD_FIELDS
    w = FilmsOnGrid(3)
    assert not w.morph_on and w.stacks == []
    assert w.phases() == ("a-C", "graphene", "hydrocarbon", "PMMA", "Au")
    # an inert new field (domains are not drawn while the film is continuous) changes nothing
    g = Grid(96, 96, 0.4e-6, 30e-6, -20e-6, 0.3)
    _same(
        w.render(g), FilmsOnGrid(3, {"domain_size_um": [1.0, 2.0], "stack_count": [3, 3]}).render(g)
    )
    # these fields are inert too while what they tune is off
    inert = {
        "hole_film2_coupling": 0.2,
        "hole_film2_intact_fraction": 0.3,
        "hole_tear_jag": 0.5,
        "hole_tear_treated_fraction": 0.4,
        "crumple_fill_size_um": [0.1, 0.2],
        "crumple_fill_centre_gain": 0.7,
        "stack_twist_antiparallel_fraction": 0.9,
        "domain_bilayer_inverted_fraction": 0.6,
        "overlayer_mottle_octaves": 3,
    }
    assert not _tmd.active(FilmsOnGridSpec.from_dict(inert))
    _same(w.render(g), FilmsOnGrid(3, inert).render(g))


def test_placement_weights_of_the_old_carriers_are_their_areas() -> None:
    """``generate`` draws a box by its weight when a world has weights, by its area without:
    the films world's weights on a mesh or the simple chip ARE the areas, the same floats."""
    for spec in ({}, {"carrier": "chip"}):
        w = FilmsOnGrid(4, spec)
        b = w.placement_boxes()
        np.testing.assert_array_equal(
            w.placement_weights(), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        )


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def test_ws2_and_mose2_are_layered_phases_with_their_spacings() -> None:
    from autoacem_scene.materials import PHASES, atoms_per_nm
    from autoacem_scene.worlds._common import _unit_nm

    for key, a, d in (("WS2", 3.1599, 0.6178), ("MoSe2", 3.299, 0.6469)):
        ph = PHASES[key]
        assert ph.unit == "layer" and ph.kind == "layered" and _unit_nm(key) == d
        # one metal and two chalcogens per (sqrt 3 / 2) a^2
        assert atoms_per_nm(key) == pytest.approx(3.0 / (math.sqrt(3.0) / 2.0 * a * a))
    # areal mass of a layer (ng/mm^2)
    for key, want in (("WS2", 4.76), ("MoSe2", 4.50), ("MoS2", 3.07)):
        from autoacem_scene.materials import ATOMIC_WEIGHT

        g_per_a2 = sum(ATOMIC_WEIGHT[z] * n for z, n in PHASES[key].composition) / 6.02214076e23
        assert g_per_a2 * 1e20 * 1e9 / 1e6 == pytest.approx(want, rel=0.01)


# ---------------------------------------------------------------------------------------------
# mass
# ---------------------------------------------------------------------------------------------


def _total(mm: MaterialMap, key: str) -> float:
    return float(mm.amounts.get(key, np.zeros(1)).sum(dtype=np.float64)) * mm.grid.pixel_m**2


def test_domains_hold_their_area_and_their_nuclei() -> None:
    """The base film is the union of the clipped domains (each labelled with its area), once;
    the nuclei add their layers."""
    spec = {
        **QUIET,
        **DOMAINS,
        "support": "none",
        **WINDOW,
        "domain_overlap_fraction": 0.0,
        "film_phase": "MoS2",
        "domain_multilayer_fraction": 0.0,
    }
    w = FilmsOnGrid(9, spec)
    g = Grid(400, 400, 0.15e-6, 20 * UM, 10 * UM)
    mm = w.render(g)
    inside = [
        i
        for i in mm.instances
        if i.cls == "domain"
        and i.pixels.size
        and np.all(i.weights[np.isin(i.pixels, _edge_pixels(g))] == 0)
    ]
    dom_area = sum(i.attrs["area_um2"] for i in mm.instances if i.cls == "domain") * UM**2
    nuc_area = sum(i.attrs["area_um2"] for i in mm.instances if i.cls == "film_2L") * UM**2
    film = _total(mm, "MoS2")
    assert inside  # some domains lie wholly in the view
    covered = sum(float(i.weights.sum()) for i in mm.instances if i.cls == "domain") * g.pixel_m**2
    assert film == pytest.approx(covered + nuc_area, rel=0.02)
    assert covered <= dom_area * (1 + 1e-6)


def _edge_pixels(g: Grid) -> np.ndarray:
    m = np.zeros(g.shape, dtype=bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = True
    return np.flatnonzero(m)


def test_the_mean_of_unresolved_domains_is_the_drawn_coverage() -> None:
    """A view too coarse to draw the domains takes their coverage: over a large area the
    drawn domains hold the same film share (a Boolean model: 1 - exp(-N <A>))."""
    spec = dict(
        QUIET,
        film_extent="domains",
        domain_size_um=[3.0, 6.0],
        domain_coverage=0.5,
        support="none",
        carrier="chip",
        chip_windows=1,
        chip_window_um=400.0,
        chip_window_pitch_um=500.0,
    )
    w = FilmsOnGrid(4, spec)
    drawn = []
    for k in range(6):
        g = Grid(200, 200, 0.2e-6, (-150 + 60 * k) * UM, 20 * UM)
        drawn.append(_total(w.render(g), "graphene") / (g.fov_x_m * g.fov_y_m))
    coarse = Grid(64, 64, 4e-6, 0.0, 0.0)
    m = w.render(coarse)
    mean = float(m.amounts["graphene"][16:48, 16:48].mean())
    assert mean == pytest.approx(_tmd.domain_model(w.spec).coverage, rel=1e-6)
    assert float(np.mean(drawn)) == pytest.approx(mean, rel=0.15)


def test_film_borne_features_sit_on_the_domains() -> None:
    spec = dict(
        DOMAINS,
        domain_coverage=0.3,
        bubble_per_100um2=5.0,
        fold_per_100um2=0.0,
        wrinkle_per_100um2=0.0,
        crumple_per_100um2=0.0,
        support="continuous",
        pmma_cluster_per_100um2=0.0,
        few_layer_per_100um2=0.3,
    )
    w = FilmsOnGrid(8, spec)
    g = Grid(256, 256, 0.2e-6, 20 * UM, 10 * UM)
    mm = w.render(g)
    dom = np.zeros(g.nx * g.ny)
    for i in mm.instances:
        if i.cls == "domain":
            dom[i.pixels] += i.weights
    feats = [i for i in mm.instances if i.cls in ("bubble", "film_few")]
    assert feats
    for f in feats:
        assert float(np.sum(f.weights * (dom[f.pixels] > 0))) >= 0.95 * float(f.weights.sum())


# ---------------------------------------------------------------------------------------------
# contrast
# ---------------------------------------------------------------------------------------------


def test_ws2_reads_brighter_than_mos2_in_haadf() -> None:
    """A lateral heterostructure's WS2 shell over a hole scatters ~2.4x what its MoS2 core does."""
    from autoacem_scene import imaging
    from autoacem_scene.types import StemDetector, StemOptics

    w = FilmsOnGrid(
        3,
        dict(
            QUIET,
            support="none",
            film_extent="flakes",
            film_phase="MoS2",
            film_phase_2="WS2",
            stack_count=[1, 1],
            stack_thin_fraction=0.0,
            stack_terraces=[1, 1],
            stack_layers=[2, 2],
            stack_thin_layers=[1, 1],
            stack_partner_layers=[2, 2],
            stack_overlap_fraction=[0.3, 0.3],
            adsorbate_nm_per_sheet=0.0,
        ),
    )
    st = w.stacks[0]
    x0, y0 = np.minimum(st.poly.min(axis=0), st.partner.min(axis=0))
    x1, y1 = np.maximum(st.poly.max(axis=0), st.partner.max(axis=0))
    side = 1.1 * max(x1 - x0, y1 - y0)
    g = Grid(128, 128, side / 128, 0.5 * (x0 + x1), 0.5 * (y0 + y1))
    mm = w.render(g)
    op = StemOptics(300e3, 30e-3, (StemDetector("HAADF", 61e-3, 200e-3),), current_a=40e-12)
    e = imaging.stem_expected(mm, op)["HAADF"]
    mos2 = (mm.amounts["MoS2"] > 1.99) & (mm.amounts.get("WS2", np.zeros(g.shape)) == 0)
    ws2 = (mm.amounts["WS2"] > 1.99) & (mm.amounts["MoS2"] == 0)
    assert mos2.sum() > 20 and ws2.sum() > 20
    assert float(e[ws2].mean()) / float(e[mos2].mean()) == pytest.approx(2.38, rel=0.1)


# ---------------------------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------------------------


def test_clip_convex_matches_the_scalar_clip() -> None:
    rng = np.random.default_rng(0)
    n = 300
    from autoacem_scene.worlds._common import _hexagons

    P = _hexagons(np.zeros(n), np.zeros(n), rng.uniform(0, 2, n), rng.uniform(0.5, 1.0, (n, 6)))
    ang = rng.uniform(0, 2 * math.pi, n)
    pn = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    ph = rng.uniform(-1.2, 1.2, n)
    out, cnt, tag = _tmd.clip_convex(
        P, np.full(n, 6), np.tile(np.arange(6), (n, 1)), pn, ph, np.full(n, 9)
    )
    for k in range(n):
        ref = _clip_poly(
            [(float(x), float(y), t) for (x, y), t in zip(P[k], range(6), strict=True)],
            _Plane(float(pn[k, 0]), float(pn[k, 1]), float(ph[k])),
            9,
        )
        if len(ref) < 3:
            assert cnt[k] == 0
            continue
        assert cnt[k] == len(ref)
        np.testing.assert_allclose(out[k, : cnt[k]], _verts(ref), atol=1e-12)
        assert tag[k, : cnt[k]].tolist() == [t for _, _, t in ref]
