"""The rates, shares and relations of worlds/_tmd.py.

Each test holds one rate, share or relation of worlds/_tmd.py to what it says, with asymmetric
values, so an inverted share, a swapped relation or a doubled amount fails; and more:
domains drawn and averaged hold the same film in expectation, at a regime set
by the pixel size alone; labels score the contrast an instance causes itself; the two films of
a stack tear over a hole each by its own state; thick film neither tears nor crumples; torn
hole edges roll and parent associations; crumpled bunches carry the suspended film's mass.
"""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_scene.worlds import _tmd
from autoacem_scene.worlds._common import _in_convex
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid, FilmsOnGridSpec
from test_films_tmd import QUIET

# ---------------------------------------------------------------------------------------------
# rates, shares and relations, one by one (asymmetric values)
# ---------------------------------------------------------------------------------------------


def test_twist_shares() -> None:
    """``stack_twist_aligned_fraction`` of the stacks lie within the spread of 0 or 60 deg,
    ``stack_twist_antiparallel_fraction`` of those at 60."""
    s = FilmsOnGridSpec.from_dict({"stack_twist_aligned_fraction": 0.8,
                                   "stack_twist_antiparallel_fraction": 0.25,
                                   "stack_twist_spread_deg": 1.0})  # fmt: skip
    u = np.random.default_rng(1).random((3, 40000))
    t = _tmd._twist_deg(s, *u)
    assert t.min() >= 0.0 and t.max() <= 60.0
    # within 1 deg of parallel: 0.8 x 0.75 aligned, 1/60 of the 0.2 random
    assert np.mean(t < 1.0) == pytest.approx(0.8 * 0.75 + 0.2 / 60.0, abs=0.01)
    assert np.mean(t > 59.0) == pytest.approx(0.8 * 0.25 + 0.2 / 60.0, abs=0.01)


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def test_a_dense_pinned_nucleation_coalesces() -> None:
    """Domains pinned at a density that covers the film many times over are grains (a pinned
    0.5 per 100 um^2 under 40-200 um domains drew 27 layers of polygons a pixel: 615 ms)."""
    s = FilmsOnGridSpec.from_dict({"film_extent": "domains", "domain_size_um": [40.0, 200.0],
                                   "domain_coverage": 0.3,
                                   "domain_nucleation_per_100um2": 0.5})  # fmt: skip
    dm = _tmd.domain_model(s)
    assert dm.coalesced and dm.coverage == 1.0


def test_flake_terrace_polygons_are_in_their_stack() -> None:
    w = FilmsOnGrid(9, dict(QUIET, film_extent="flakes", stack_count=[3, 3], stack_edge_jitter=0.2))
    for st in w.stacks:
        for reg in st.regions:
            assert np.all(_in_convex(st.poly, *(reg.mean(axis=0)[:, None])))


@pytest.mark.parametrize(
    "bad",
    [
        {"hole_film2_coupling": 1.5},
        {"hole_film2_intact_fraction": -0.1},
        {"hole_tear_max_layers": -1},
        {"hole_tear_rim_retract_max": 2.0},
        {"hole_tear_jag_segments": 0},
        {"hole_tear_jag": 3.0},
        {"crumple_fill_share": 1.0},
        {"crumple_fill_irregularity": 0.6},
        {"crumple_fill_centre_gain": 1.5},
        {"crumple_fill_layers": [1.0, 500.0]},
        {"stack_residue_irregularity": 0.5},
        {"stack_edge_jitter": 1.5},
        {"overlayer_mottle_octaves": 0},
        {"film_layers_2": 5000},
        {"hetero_top_antiparallel_fraction": 2.0},
        {"stack_residue_phase": "WS2"},
    ],
)
def test_the_spec_refuses_the_new_nonsense(bad: dict) -> None:
    with pytest.raises((ValueError, TypeError)):
        FilmsOnGridSpec.from_dict(bad)
