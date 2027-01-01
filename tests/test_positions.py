"""Saved stage positions: the registry AutoScript does not keep.

The column exposes no way to register stage positions, so AutoACEM owns them: every survey rung
banks its important points at completion, and the console can later show and drive to them.
Twin-only, like the rest of the suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autoacem.instrument.types import utc_now
from autoacem.positions import PositionStore, SavedPosition, positions_from_result
from autoacem.recipes import FindCarrierEdge, FindCarrierTeeth, InspectFlanks
from autoacem.recipes.engine import RecipeResult

_UM = 1e-6


def _result(recipe: str, summary: dict, data_keys: list[str] | None = None) -> RecipeResult:
    now = utc_now()
    return RecipeResult(
        recipe=recipe,
        started_at=now,
        finished_at=now,
        succeeded=True,
        data_keys=data_keys or ["series-1"],
        summary=summary,
    )


# -- the store --------------------------------------------------------------------


def test_store_round_trips_positions_through_its_file(tmp_path: Path) -> None:
    store = PositionStore(tmp_path / "positions.json")
    assert store.list() == ()

    position = SavedPosition(
        label="edge anchor",
        x_m=-450 * _UM,
        y_m=20 * _UM,
        kind="edge_anchor",
        recipe=FindCarrierEdge.name,
        data_key="series-1",
        saved_at=utc_now(),
    )
    store.add(position)

    reloaded = PositionStore(tmp_path / "positions.json")
    assert reloaded.list() == (position,)


def test_store_removes_by_id_and_tolerates_a_missing_file(tmp_path: Path) -> None:
    store = PositionStore(tmp_path / "positions.json")
    first = SavedPosition(
        label="a", x_m=0.0, y_m=0.0, kind="manual", recipe=None, data_key=None,
        saved_at=utc_now(),
    )
    second = SavedPosition(
        label="b", x_m=1 * _UM, y_m=2 * _UM, kind="manual", recipe=None, data_key=None,
        saved_at=utc_now(),
    )
    store.extend([first, second])
    store.remove(first.position_id)
    assert store.list() == (second,)


def test_store_renames_in_place_and_persists_the_new_label(tmp_path: Path) -> None:
    store = PositionStore(tmp_path / "positions.json")
    position = SavedPosition(
        label="tooth 2 return root", x_m=0.0, y_m=0.0, kind="tooth_root",
        recipe="find_carrier_teeth", data_key="k", saved_at=utc_now(),
    )
    store.add(position)
    store.rename(position.position_id, "the good lamella site")

    reloaded = PositionStore(tmp_path / "positions.json")
    assert [p.label for p in reloaded.list()] == ["the good lamella site"]
    assert reloaded.list()[0].position_id == position.position_id
    assert reloaded.list()[0].kind == "tooth_root"  # provenance survives the rename


# -- harvesting recipe results ----------------------------------------------------


def test_edge_search_banks_its_anchor() -> None:
    result = _result(
        FindCarrierEdge.name,
        {"anchor_x_m": -450 * _UM, "anchor_y_m": 12 * _UM},
    )
    positions = positions_from_result(result)
    assert [p.kind for p in positions] == ["edge_anchor"]
    assert positions[0].x_m == pytest.approx(-450 * _UM)
    assert positions[0].y_m == pytest.approx(12 * _UM)
    assert positions[0].recipe == FindCarrierEdge.name
    assert positions[0].data_key == "series-1"


def test_teeth_search_banks_the_carrier_line_anchor_and_every_root() -> None:
    result = _result(
        FindCarrierTeeth.name,
        {
            "main_edge_fit": {"anchor": {"x": -250 * _UM, "y": -53 * _UM}},
            "teeth": [
                {
                    "departure_root": {"x": -280 * _UM, "y": -60 * _UM},
                    "return_root": {"x": -220 * _UM, "y": -46 * _UM},
                },
                {
                    "departure_root": {"x": 170 * _UM, "y": 43 * _UM},
                    "return_root": {"x": 230 * _UM, "y": 57 * _UM},
                },
            ],
        },
    )
    positions = positions_from_result(result)
    kinds = [p.kind for p in positions]
    assert kinds == ["edge_anchor", "tooth_root", "tooth_root", "tooth_root", "tooth_root"]
    labels = [p.label for p in positions]
    assert "tooth 1 departure root" in labels
    assert "tooth 2 return root" in labels
    by_label = {p.label: p for p in positions}
    assert by_label["tooth 2 departure root"].x_m == pytest.approx(170 * _UM)


def test_flank_walk_banks_each_confirmed_lamella() -> None:
    result = _result(
        InspectFlanks.name,
        {
            "lamellae": [
                {
                    "flank_x_m": -281.6 * _UM,
                    "center_y_m": 27.4 * _UM,
                    "tooth_index": 1,
                    "flank": "departure",
                },
                {
                    "flank_x_m": 672.9 * _UM,
                    "center_y_m": 268.0 * _UM,
                    "tooth_index": 3,
                    "flank": "return",
                },
            ]
        },
    )
    positions = positions_from_result(result)
    assert [p.kind for p in positions] == ["lamella", "lamella"]
    assert positions[0].label == "lamella: tooth 1 departure flank"
    assert positions[1].y_m == pytest.approx(268.0 * _UM)


def test_unmapped_recipes_and_toothless_summaries_bank_nothing() -> None:
    assert positions_from_result(_result("single_haadf", {"whatever": 1})) == []
    assert positions_from_result(_result(FindCarrierTeeth.name, {"teeth": []})) == []
