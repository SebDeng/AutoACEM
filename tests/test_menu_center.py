"""The Run dock as a menu, and workflows composed of workflows.

Two halves of one thing. A workflow made of other workflows only helps if its
parameters do not have to be re-declared flat — otherwise the duplication the
plan protocol removed from ``run()`` bodies reappears in ``Params`` classes —
so nested schemas and the composed recipe land together and are tested
together.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, Field
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QGroupBox

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.qtui.forms import ParamsForm
from autoacem.qtui.navigation import workflow_entries
from autoacem.qtui.panels.run_panel import RunPanel
from autoacem.recipes import RECIPES, SurveyTuneAtlas
from autoacem.recipes.engine import Engine


def _stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, EventBus, Engine]:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=400))
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    return twin, store, bus, Engine(twin, store, bus)


# -- nested parameter forms --------------------------------------------------


def test_nested_models_render_as_groups_not_text_boxes(qtbot) -> None:
    form = ParamsForm(SurveyTuneAtlas.Params.model_json_schema())
    qtbot.addWidget(form)

    assert set(form._groups) == {"focus", "atlas"}
    # What the workflow lifted to its own top level is what it genuinely owns.
    assert set(form._widgets) == {"refocus_every", "refocus_max_excursion_m"}
    groups = [w.title() for w in form.findChildren(QGroupBox)]
    assert "Focus" in groups and "Atlas" in groups  # field names, not "Params"


def test_nested_values_round_trip_through_pydantic(qtbot) -> None:
    form = ParamsForm(SurveyTuneAtlas.Params.model_json_schema())
    qtbot.addWidget(form)

    values = form.values()
    assert values["focus"]["min_step_m"] == pytest.approx(2e-8)  # SI, from 20 nm
    assert values["atlas"]["rows"] == 3
    params = SurveyTuneAtlas.Params.model_validate(values)
    assert params.refocus_every == 3
    assert params.focus.min_step_m == pytest.approx(2e-8)


def test_schema_bounds_reach_the_widget(qtbot) -> None:
    """`overlap` is ge=0, le=0.5 — the form refuses -3.0 rather than let
    the run be the thing that notices."""
    form = ParamsForm(RECIPES["grid_atlas"].Params.model_json_schema())
    qtbot.addWidget(form)

    widget, kind, _unit = form._widgets["overlap"]
    assert kind == "number"
    assert isinstance(widget, QDoubleSpinBox)
    assert widget.minimum() == pytest.approx(0.0)
    assert widget.maximum() == pytest.approx(0.5)


def test_booleans_and_enums_are_not_text_boxes(qtbot) -> None:
    class Params(BaseModel):
        blank_first: bool = False
        detector: str = Field(default="HAADF", json_schema_extra={"enum": ["HAADF", "BF"]})

    form = ParamsForm(Params.model_json_schema())
    qtbot.addWidget(form)

    check, kind, _ = form._widgets["blank_first"]
    assert kind == "boolean"
    assert isinstance(check, QCheckBox)
    combo, kind, _ = form._widgets["detector"]
    assert kind == "enum"
    assert isinstance(combo, QComboBox)
    values = form.values()
    assert values["blank_first"] is False  # a bool, not the string "False"
    assert values["detector"] == "HAADF"


# -- the menu ----------------------------------------------------------------


def test_the_workflow_menu_groups_by_category_and_explains_itself(qtbot) -> None:
    panel = RunPanel(dict(RECIPES))
    qtbot.addWidget(panel)

    entries = workflow_entries(RECIPES, panel.select_recipe)
    assert {entry.category for entry in entries} >= {"Acquire", "Survey", "Tune", "Series"}
    assert {entry.key for entry in entries} == {f"workflow:{name}" for name in RECIPES}
    assert all(entry.description for entry in entries)
    entries[0].activate()
    assert panel.current_recipe == next(iter(RECIPES))


def test_every_recipe_declares_its_menu_metadata() -> None:
    """The four divergent title tables are gone; this is what replaced them."""
    for name, recipe_cls in RECIPES.items():
        assert recipe_cls.title, f"{name} has no title"
        assert recipe_cls.summary, f"{name} has no summary"
        assert recipe_cls.category, f"{name} has no category"


# -- the composed workflow ---------------------------------------------------


def test_a_workflow_made_of_workflows_runs_and_keeps_the_focus(tmp_path: Path) -> None:
    twin, _store, bus, engine = _stack(tmp_path)
    labels: list[str] = []
    bus.subscribe(
        lambda e: labels.append(str(e.payload.get("label"))) if e.kind == "step.progress" else None
    )
    twin.set_field_of_view(2e-6)
    twin.set_defocus(3e-7)

    result = engine.run(
        SurveyTuneAtlas(),
        {
            "focus": {"size_px": 32, "max_iterations": 8, "min_improvement": 0.0},
            "atlas": {"rows": 2, "cols": 3, "size_px": 32},
            "refocus_every": 2,
        },
    )
    assert result.succeeded is True
    assert result.summary["tiles"] == 6

    # The periodic retune fired: `between`/`every` is what makes "refocus every
    # N tiles" two arguments instead of a seventh bespoke loop.
    assert labels.count("atlas tile") == 6
    assert labels.count("climb defocus") > 8

    # The child workflow's `commit` earned the focus, and the parent declared
    # it keepable — so it survives the engine's restore.
    assert twin.get_defocus() == pytest.approx(result.summary["final_focus_m"])
    assert twin.get_defocus() != pytest.approx(3e-7)
    twin.close()


def test_the_summary_reports_the_focus_the_column_actually_holds(
    tmp_path: Path,
) -> None:
    """With refocus_every set, the opening autofocus's answer stops being true
    partway through; reporting it would name a defocus that has not held for
    most of the run."""
    twin, _store, _bus, engine = _stack(tmp_path)
    twin.set_field_of_view(2e-6)
    twin.set_defocus(3e-7)

    result = engine.run(
        SurveyTuneAtlas(),
        {
            "focus": {"size_px": 32, "max_iterations": 8, "min_improvement": 0.0},
            "atlas": {"rows": 2, "cols": 2, "size_px": 32},
            "refocus_every": 1,
        },
    )
    assert result.summary["final_focus_m"] != result.summary["initial_focus_m"]
    assert twin.get_defocus() == pytest.approx(result.summary["final_focus_m"])
    twin.close()


# -- the derived preview -----------------------------------------------------


def test_the_plan_preview_is_derived_and_touches_nothing(tmp_path: Path) -> None:
    twin, _store, _bus, engine = _stack(tmp_path)
    twin.set_defocus(1e-7)
    before = twin.get_defocus()

    outline = engine.outline(
        SurveyTuneAtlas(),
        {"atlas": {"rows": 2, "cols": 2, "size_px": 32}, "refocus_every": 2},
    )
    labels = [step["label"] for step in outline["steps"]]
    # The composed shape is visible: focus, tiles, refocus, tiles.
    assert labels[0] == "climb defocus"
    assert "atlas tile" in labels
    assert labels.count("climb defocus") >= 2, labels
    assert outline["approximate"] is True  # a hill climb branches on measurements

    assert twin.get_defocus() == pytest.approx(before)  # nothing written
    assert not list((tmp_path / "acquisitions").glob("*.h5"))  # nothing archived
    twin.close()


def test_preview_names_an_upper_bound_on_acquisitions(tmp_path: Path) -> None:
    twin, _store, _bus, engine = _stack(tmp_path)
    outline = engine.outline(RECIPES["grid_atlas"](), {"rows": 3, "cols": 4})
    assert outline["acquisitions"] == 12
    twin.close()


def test_the_panel_renders_a_derived_outline(qtbot) -> None:
    panel = RunPanel(dict(RECIPES))
    qtbot.addWidget(panel)
    assert panel._plan_box.isVisible() is False

    panel.show_plan(
        {
            "steps": [{"label": "climb defocus", "count": 12}, {"label": "atlas tile", "count": 9}],
            "acquisitions": 21,
            "approximate": True,
        }
    )
    text = panel._plan_label.text()
    assert "1. climb defocus  x12" in text
    assert "2. atlas tile  x9" in text
    # Never "at most": a dry run always takes the shortest search path.
    assert "at least 21 acquisitions" in text
    assert "approximate" in text
