"""Regressions of the menu centre.

They are grouped here rather than scattered because they share a cause worth naming: three of them
are the seam between two pieces that were each tested alone — the engine and the window, the plan
and the preview, the schema and the web page.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode, ScanSettings
from autoacem.plans import Axis, PlanDriver, Set, Stopped, commit, scoped
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.forms import ParamsForm
from autoacem.qtui.panels.run_panel import RunPanel
from autoacem.recipes import RECIPES
from autoacem.recipes.autofocus import AutofocusHillClimb
from autoacem.recipes.engine import Engine, Recipe, RecipeContext


def _stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, EventBus, Engine]:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=400))
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    return twin, store, bus, Engine(twin, store, bus)


def test_preview_plan_actually_works_in_the_console(qtbot, tmp_path: Path) -> None:
    """The engine and the outline were both tested; the line joining them was
    not, and it raised AttributeError on every single click — swallowed by a
    blanket except and rendered as though it were a plan step."""
    config = SiteConfig(
        name="preview-console",
        backend=TwinBackendConfig(seed=3, particle_count=60),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    console = ConsoleWindow(config)
    qtbot.addWidget(console)
    panel = console._run_panel

    panel.select_recipe("grid_atlas")
    assert panel._current_name == "grid_atlas"

    panel._preview_button.click()
    text = panel._plan_label.text()
    assert "preview failed" not in text, text
    assert "atlas tile" in text
    console.close()


def test_an_unknown_selection_does_not_discard_typed_parameters(qtbot) -> None:
    panel = RunPanel(dict(RECIPES))
    qtbot.addWidget(panel)
    panel.select_recipe("grid_atlas")
    panel.set_params({"rows": 9})
    assert not panel.select_recipe("survey")  # categories are not workflows
    assert panel.current_recipe == "grid_atlas"
    assert panel.current_params()["rows"] == 9
    assert panel._run_button.isEnabled()


def test_changing_a_parameter_retires_the_plan(qtbot) -> None:
    """A plan derived from one set of parameters must not sit beside another."""
    panel = RunPanel(dict(RECIPES))
    qtbot.addWidget(panel)
    panel.select_recipe(next(iter(RECIPES)))

    panel.show_plan({"steps": [{"label": "acquire", "count": 1}], "acquisitions": 1})
    assert panel._plan_box.isVisible() is False or panel._plan_label.text()

    widget = next(iter(panel._form._widgets.values()))[0]
    if hasattr(widget, "setValue"):
        widget.setValue(widget.value() + 1)
    else:
        widget.setText("BF")
    assert panel._plan_box.isVisible() is False


def test_a_preview_never_writes_even_when_a_plan_uses_scoped(tmp_path: Path) -> None:
    """scope close called _write_axis directly, bypassing the dry-run gate — a
    button whose tooltip says "the column is not touched" issued a real move."""
    twin, store, bus, _engine = _stack(tmp_path)
    ctx = RecipeContext(microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="t")
    writes: list[float] = []
    original = twin.set_defocus
    twin.set_defocus = lambda v: writes.append(v)  # type: ignore[method-assign]

    axis = Axis.defocus(restore="step")

    def body() -> Any:
        yield Set(axis=axis, value=9e-7)
        return None

    def plan() -> Any:
        yield from scoped("borrow", [axis], body)

    PlanDriver(ctx, dry_run=True).drive(plan())
    assert writes == [], f"a dry run wrote to the column: {writes}"
    twin.set_defocus = original  # type: ignore[method-assign]
    twin.close()


def test_a_stop_keeps_the_committed_focus_not_the_search_position(
    tmp_path: Path,
) -> None:
    """A composed workflow re-tunes the same axis many times. Re-reading the
    column at stop time keeps wherever the search happened to be standing; what
    must be kept is the last value the plan committed and witnessed.

    Driven directly rather than through a timed stop, because a test whose
    assertion sits behind an `if` proves nothing.
    """
    twin, _store, _bus, engine = _stack(tmp_path)
    twin.set_defocus(1e-7)

    class Committer(Recipe):
        name = "committer"
        optical_mode = OpticalMode.STEM
        keep_on_success = frozenset({"defocus_m"})
        summary = "test double"
        title = "Committer"

        class Params(BaseModel):
            pass

        def plan(self, _params: Any) -> Any:
            axis = Axis.defocus(restore="keep")
            settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
            # Commit a real, witnessed focus...
            yield from commit({axis: 4e-7}, settings=settings, detector="HAADF", prefix="committed")
            # ...then wander off, the way a later refocus's search does, and
            # be stopped mid-wander.
            yield Set(axis=axis, value=9e-7)
            raise Stopped("operator asked")

    result = engine.run(Committer())
    assert result.stopped is True
    assert result.summary["kept"] == ["defocus_m"]
    assert twin.get_defocus() == pytest.approx(4e-7), (
        "the committed focus must be kept, not the 9e-7 the search was standing on"
    )
    twin.close()


def test_a_truncated_preview_says_it_was_truncated(tmp_path: Path) -> None:
    twin, store, bus, _engine = _stack(tmp_path)
    ctx = RecipeContext(microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="t")
    driver = PlanDriver(ctx, dry_run=True, dry_run_budget=12)
    outline = driver.outline(
        RECIPES["grid_atlas"]().plan(RECIPES["grid_atlas"].Params(rows=20, cols=20))
    )
    assert outline["truncated"] is True
    assert outline["exact"] is False
    panel_text_source = {"steps": outline["steps"], **outline}
    assert panel_text_source["acquisitions"] < 400
    twin.close()


def test_the_preview_shows_the_steps_that_are_not_loops(tmp_path: Path) -> None:
    """guard, commit and the montage do things an operator cares about; a
    preview built only from loop markers never mentioned them."""
    twin, _store, _bus, engine = _stack(tmp_path)
    labels = [step["label"] for step in engine.outline(AutofocusHillClimb())["steps"]]
    assert "signal check" in labels
    assert "commit best + witness frame" in labels

    atlas_labels = [
        step["label"]
        for step in engine.outline(RECIPES["grid_atlas"](), {"rows": 2, "cols": 2})["steps"]
    ]
    assert "stitch and archive the map" in atlas_labels
    twin.close()


def test_an_integer_with_only_a_maximum_may_still_be_negative(qtbot) -> None:
    class Params(BaseModel):
        offset: int = Field(default=0, le=10)

    form = ParamsForm(Params.model_json_schema())
    qtbot.addWidget(form)
    spin, _kind, _unit = form._widgets["offset"]
    assert spin.minimum() < 0, "an absent minimum is not zero"
    assert spin.maximum() == 10


def test_exclusive_bounds_are_not_offered_as_attainable(qtbot) -> None:
    class Params(BaseModel):
        fraction: float = Field(default=0.5, gt=0.0, lt=1.0)

    form = ParamsForm(Params.model_json_schema())
    qtbot.addWidget(form)
    spin, _kind, _unit = form._widgets["fraction"]
    assert spin.minimum() > 0.0
    assert spin.maximum() < 1.0


def test_a_bounded_unit_scaled_float_round_trips_inside_the_model(qtbot) -> None:
    """1e-6 / 1e-9 is 999.9999999999999; rounding the endpoint to the widget's
    decimals and multiplying back overshot le=1e-6 by one ULP, so clamping to
    the advertised maximum produced a value pydantic rejects."""

    class Params(BaseModel):
        span_m: float = Field(
            default=1e-7, ge=1e-9, le=1e-6, json_schema_extra={"unit": "m", "scale": "nm"}
        )

    form = ParamsForm(Params.model_json_schema())
    qtbot.addWidget(form)
    spin, _kind, _unit = form._widgets["span_m"]
    spin.setValue(spin.maximum())
    Params.model_validate(form.values())  # must not raise


def test_the_service_serves_and_accepts_a_nested_workflow_schema(tmp_path: Path) -> None:
    """The web form's contract, tested at the seam Python can reach.

    /api/recipes must ship the $defs a nested schema needs, and the nested
    payload a form built from it produces must be accepted. The browser-side
    rendering is JavaScript and untestable here — which is exactly why it was
    the half that got missed.
    """
    from fastapi.testclient import TestClient

    from autoacem.service import create_app

    config = SiteConfig(
        name="nested-schema",
        backend=TwinBackendConfig(seed=3, particle_count=60),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    with TestClient(create_app(config)) as client:
        entry = next(
            r for r in client.get("/api/recipes").json() if r["name"] == "survey_tune_atlas"
        )
        schema = entry["schema"]
        assert schema.get("$defs"), "a nested schema without $defs cannot be rendered"
        assert "$ref" in str(schema["properties"]["focus"])
        assert entry["summary"] and entry["category"]

        started = client.post(
            "/api/runs",
            json={
                "recipe": "survey_tune_atlas",
                "params": {
                    "focus": {"size_px": 32, "max_iterations": 4, "min_improvement": 0.0},
                    "atlas": {"rows": 1, "cols": 2, "size_px": 32},
                    "refocus_every": 0,
                },
            },
        )
        assert started.status_code == 202
        run_id = started.json()["run_id"]
        summary = {"state": "running"}
        for _ in range(600):
            summary = client.get(f"/api/runs/{run_id}").json()
            if summary["state"] != "running":
                break
        assert summary["state"] == "succeeded", summary.get("error")
