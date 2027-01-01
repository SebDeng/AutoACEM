"""Three multi-frame recipes: grid_atlas, focal_series, tilt_series (twin-only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PySide6.QtWidgets import QDoubleSpinBox

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.qtui.forms import ParamsForm, field_label
from autoacem.recipes import RECIPES
from autoacem.recipes.engine import Engine
from autoacem.recipes.focal_series import FocalSeries
from autoacem.recipes.grid_atlas import GridAtlas
from autoacem.recipes.tilt_series import TiltSeries
from autoacem.service import create_app


def _make_stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, Engine]:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=500))
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    return twin, store, Engine(twin, store, bus)


def test_grid_atlas_tiles_move_and_restore(tmp_path: Path) -> None:
    twin, store, engine = _make_stack(tmp_path)
    result = engine.run(GridAtlas(), {"rows": 2, "cols": 2, "overlap": 0.2, "size_px": 64})
    assert result.succeeded is True
    summary = result.summary
    assert summary["tiles"] == 4
    assert summary["rows"] == 2
    assert summary["cols"] == 2
    fov = summary["field_of_view_m"]
    step = summary["step_m"]
    assert fov == pytest.approx(2e-6)
    assert step == pytest.approx(fov * 0.8)

    tiles_key = summary["tiles_key"]
    map_key = summary["map_key"]
    assert tiles_key.startswith("atlas-tiles-")
    assert summary["keys"] == [tiles_key, map_key]
    assert result.data_keys == [tiles_key, map_key]

    # One key, rows*cols frames in row-major order; each frame's stage
    # metadata records the commanded tile position.
    tiles = store.get_frames(tiles_key)
    assert len(tiles) == 4
    for frame in tiles:
        assert frame.data.shape == (64, 64)
    assert tiles[0].metadata.stage.x == pytest.approx(0.0)  # (row 0, col 0)
    assert tiles[0].metadata.stage.y == pytest.approx(0.0)
    assert tiles[1].metadata.stage.x == pytest.approx(step)  # (row 0, col 1)
    assert tiles[1].metadata.stage.y == pytest.approx(0.0)
    assert tiles[-1].metadata.stage.x == pytest.approx(step)  # (row 1, col 1)
    assert tiles[-1].metadata.stage.y == pytest.approx(step)

    # The map pastes tiles at the exact grid geometry: step 64*0.8 ≈ 51 px.
    map_frame = store.get_frames(map_key)[0]
    step_px = round(64 * 0.8)
    expected_edge = step_px + 64
    assert map_frame.data.shape == (expected_edge, expected_edge)
    assert map_frame.metadata.extra["composite"] == "montage"

    grid = summary["grid"]
    assert len(grid) == 4
    by_cell = {(tile["row"], tile["col"]): tile for tile in grid}
    for (row, col), tile in by_cell.items():
        assert tile["index"] == row * 2 + col  # row-major index into tiles_key
        assert tile["stage_x_m"] == pytest.approx(col * step)
        assert tile["stage_y_m"] == pytest.approx(row * step)

    # The twin's view follows the stage: distinct tiles see different data.
    assert not np.array_equal(tiles[0].data, tiles[-1].data)

    # Stage back at the origin after the run.
    stage = twin.get_stage()
    assert stage.x == pytest.approx(0.0)
    assert stage.y == pytest.approx(0.0)


def test_focal_series_scores_sharpness_and_restores_defocus(tmp_path: Path) -> None:
    twin, store, engine = _make_stack(tmp_path)
    assert twin.get_defocus() == pytest.approx(1e-6)

    result = engine.run(FocalSeries(), {"count": 5, "step_m": 4e-7, "size_px": 64})
    assert result.succeeded is True
    summary = result.summary
    assert summary["count"] == 5
    assert summary["step_m"] == pytest.approx(4e-7)
    assert summary["center_defocus_m"] == pytest.approx(1e-6)

    # One key for the whole series; each frame carries its own defocus.
    key = summary["key"]
    assert key.startswith("focal-series-")
    assert result.data_keys == [key]
    frames = store.get_frames(key)
    assert len(frames) == 5
    offsets = [(i - 2) * 4e-7 for i in range(5)]
    for frame, offset in zip(frames, offsets, strict=True):
        assert frame.data.shape == (64, 64)
        assert frame.metadata.defocus_m == pytest.approx(1e-6 + offset)

    metrics = summary["metrics"]
    assert len(metrics) == 5
    assert len(set(metrics)) > 1  # defocus blurs: not all frames equally sharp
    best_index = max(range(5), key=metrics.__getitem__)
    assert summary["best_index"] == best_index
    assert summary["best_offset_m"] == pytest.approx(offsets[best_index])

    # A measurement, not tuning: defocus back where it started.
    assert twin.get_defocus() == pytest.approx(1e-6)


def test_tilt_series_steps_alpha_and_restores(tmp_path: Path) -> None:
    twin, store, engine = _make_stack(tmp_path)
    result = engine.run(
        TiltSeries(),
        {"start_rad": -0.05, "end_rad": 0.05, "steps": 3, "size_px": 64},
    )
    assert result.succeeded is True
    summary = result.summary
    assert summary["steps"] == 3
    assert summary["alphas_rad"] == pytest.approx([-0.05, 0.0, 0.05])

    # One key for the whole series; each frame carries its own stage alpha.
    key = summary["key"]
    assert key.startswith("tilt-series-")
    assert result.data_keys == [key]
    frames = store.get_frames(key)
    assert len(frames) == 3
    for frame, alpha in zip(frames, summary["alphas_rad"], strict=True):
        assert frame.metadata.stage.alpha == pytest.approx(alpha)

    assert twin.get_stage().alpha == pytest.approx(0.0)


def test_registry_has_exactly_the_nineteen_recipes() -> None:
    assert set(RECIPES) == {
        "single_haadf",
        "autofocus_hill_climb",
        "autofocus_parabola",
        "stigmate_hill_climb",
        "grid_atlas",
        "focal_series",
        "tilt_series",
        "survey_tune_atlas",
        "find_carrier_edge",
        "find_carrier_teeth",
        "map_carrier_edge",
        "inspect_flanks",
        "trace_carrier_boundary",
        "beam_pattern",
        "measure_drift",
        "measure_aberrations",
        "ptychography_scan",
        "approach_roi",
        "idpc",
    }
    assert RECIPES["grid_atlas"] is GridAtlas
    assert RECIPES["focal_series"] is FocalSeries
    assert RECIPES["tilt_series"] is TiltSeries


def test_service_lists_nineteen_recipes(tmp_path: Path) -> None:
    config = SiteConfig(
        name="service-twin",
        backend=TwinBackendConfig(seed=3, particle_count=200),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    with TestClient(create_app(config)) as client:
        response = client.get("/api/recipes")
        assert response.status_code == 200
        names = {entry["name"] for entry in response.json()}
    assert names == {
        "single_haadf",
        "autofocus_hill_climb",
        "autofocus_parabola",
        "stigmate_hill_climb",
        "grid_atlas",
        "focal_series",
        "tilt_series",
        "survey_tune_atlas",
        "find_carrier_edge",
        "find_carrier_teeth",
        "map_carrier_edge",
        "inspect_flanks",
        "trace_carrier_boundary",
        "beam_pattern",
        "measure_drift",
        "measure_aberrations",
        "ptychography_scan",
        "approach_roi",
        "idpc",
    }


def test_tilt_series_form_shows_degrees_returns_radians(qtbot) -> None:
    form = ParamsForm(TiltSeries.Params.model_json_schema())
    qtbot.addWidget(form)

    widget, kind, unit = form._widgets["start_rad"]
    assert kind == "number"
    assert unit == "deg"
    assert isinstance(widget, QDoubleSpinBox)
    assert widget.value() == pytest.approx(-5.0, abs=0.01)  # -0.0873 rad shown in deg
    assert widget.text().endswith(" °")  # unit lives in the text body
    assert field_label("start_rad") == "Start"

    values = form.values()
    assert values["start_rad"] == pytest.approx(-0.0873, abs=1e-5)
    assert values["end_rad"] == pytest.approx(0.0873, abs=1e-5)
