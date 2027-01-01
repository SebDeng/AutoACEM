"""Offscreen Qt console tests — forms, panels, and an end-to-end twin session.

Everything runs on the offscreen platform (pinned in conftest.py) against the
digital twin; no display and no hardware are ever required. The QApplication
comes from pytest-qt's ``qtbot`` fixture — never constructed here.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDoubleSpinBox

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.events import Event
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition, utc_now
from autoacem.plans import ReadSurveyContract
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.forms import ParamsForm, format_si
from autoacem.qtui.panels import ImagePanel, LogPanel, MetadataPanel
from autoacem.recipes.autofocus import AutofocusHillClimb
from autoacem.recipes.engine import Recipe
from autoacem.survey_contract import SurveyContract


class _ContractRequiredConsoleNoop(Recipe):
    name = "contract_required_console_noop"
    optical_mode = OpticalMode.STEM

    class Params(BaseModel):
        pass

    survey_contract_required = True

    def plan(self, params: Params):
        contract = yield ReadSurveyContract()
        return {"contract_admitted": contract is not None}


def _metadata(
    size_px: int = 64, pixel_size_m: float = 2e-9, defocus_m: float = 1e-6
) -> FrameMetadata:
    return FrameMetadata(
        acquired_at=utc_now(),
        detector="HAADF",
        optical_mode=OpticalMode.STEM,
        field_of_view_m=size_px * pixel_size_m,
        pixel_size_m=pixel_size_m,
        defocus_m=defocus_m,
        dwell_time_s=5e-7,
        stage=StagePosition(x=0.0, y=0.0, z=0.0, alpha=0.0, beta=0.0),
        is_beam_blanked=False,
    )


def _frame_data(size_px: int = 64, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 4096, size=(size_px, size_px)).astype(np.uint16)


# ---------------------------------------------------------------------- forms


def test_params_form_renders_autofocus_schema_human_scaled(qtbot) -> None:
    form = ParamsForm(AutofocusHillClimb.Params.model_json_schema())
    qtbot.addWidget(form)

    widget, kind, _unit = form._widgets["min_step_m"]
    assert kind == "number"
    assert isinstance(widget, QDoubleSpinBox)
    assert widget.value() == pytest.approx(20.0)  # 2e-8 m rendered in nm
    assert widget.text().endswith(" nm")  # unit lives in the text body


def test_params_form_values_return_si_units(qtbot) -> None:
    form = ParamsForm(AutofocusHillClimb.Params.model_json_schema())
    qtbot.addWidget(form)

    values = form.values()
    assert values["min_step_m"] == pytest.approx(2e-8)
    assert values["dwell_time_s"] == pytest.approx(5e-7)


def test_params_form_renders_edge_search_step_in_um(qtbot) -> None:
    """step_m must be a legible human-scaled field, not a 0.0001 double —
    the operator could not find it in the form when it rendered unitless."""
    from autoacem.recipes import FindCarrierEdge

    form = ParamsForm(FindCarrierEdge.Params.model_json_schema())
    qtbot.addWidget(form)

    widget, kind, _unit = form._widgets["step_m"]
    assert kind == "number"
    assert widget.value() == pytest.approx(200.0)  # 200e-6 m rendered in um
    assert form.values()["step_m"] == pytest.approx(200e-6)


def test_params_form_offers_runtime_detector_choices(qtbot) -> None:
    """The column's detector list becomes an editable dropdown: a free-text
    default was how a run stayed on HAADF while the operator believed
    otherwise."""
    from PySide6.QtWidgets import QComboBox

    from autoacem.recipes import FindCarrierEdge

    form = ParamsForm(
        FindCarrierEdge.Params.model_json_schema(),
        choices={"detector": ["BF-S", "DF-S", "HAADF"]},
    )
    qtbot.addWidget(form)
    widget, _kind, _unit = form._widgets["detector"]
    assert isinstance(widget, QComboBox)
    assert widget.isEditable()
    assert form.values()["detector"] == "DF-S"  # the recipe's real-grid default
    assert form.values()["metal_appearance"] == "dark"


def test_format_si_renders_defocus_in_nm() -> None:
    assert format_si("best_defocus_m", 2.5e-8) == "25.0 nm"


def test_params_form_carries_array_fields_as_a_read_only_summary(qtbot) -> None:
    from PySide6.QtWidgets import QLabel

    from autoacem.recipes.beam_pattern import BeamPattern

    form = ParamsForm(BeamPattern.Params.model_json_schema())
    qtbot.addWidget(form)
    widget, kind, _unit = form._widgets["shapes"]
    assert kind == "array" and isinstance(widget, QLabel)
    assert widget.text().startswith("1 shapes")  # the schema default: one shape
    shapes = [{"kind": "points", "vertices": [[0.1, 0.2]], "dwell_s": 0.3}]
    form.set_values({"shapes": shapes})
    assert widget.text() == "1 shapes — set from the Atomic engineering panel"
    assert form.values()["shapes"] == shapes
    assert BeamPattern.Params.model_validate(form.values()).shapes[0].dwell_s == pytest.approx(0.3)


# ----------------------------------------------------------------- ImagePanel


def test_image_panel_set_frame_and_display(qtbot) -> None:
    panel = ImagePanel("Primary")
    qtbot.addWidget(panel)

    panel.set_frame(_frame_data(), _metadata())
    assert panel._image_item.image is not None
    assert panel._image_item.image.shape == (64, 64)

    panel.set_display(colormap="viridis", autoscale=True)  # must not raise
    panel.set_display(colormap="gray", autoscale=False)

    with pytest.raises(ValueError):
        panel.set_display(colormap="not-a-colormap")


def test_image_panel_series_navigation(qtbot) -> None:
    panel = ImagePanel("Primary")
    qtbot.addWidget(panel)
    panel.show()  # child visibility flags need a shown parent

    # Three frames with distinct defocus metadata and distinct data.
    frames = [
        Frame(data=_frame_data(seed=i), metadata=_metadata(defocus_m=(i + 1) * 5e-7))
        for i in range(3)
    ]
    with qtbot.waitSignal(panel.frame_changed, timeout=2000) as first_shown:
        panel.set_frames(frames)
    assert first_shown.args == [0, frames[0].metadata]
    panel.set_caption("focal-series-test")

    assert panel._nav.isVisible()
    assert panel._slider.maximum() == 2
    assert panel._slider.value() == 0
    shown_before = np.array(panel._image_item.image)

    # Stepping via the next button changes the image and reports the metadata.
    with qtbot.waitSignal(panel.frame_changed, timeout=2000) as stepped:
        panel._next_button.click()
    assert stepped.args == [1, frames[1].metadata]
    assert panel._slider.value() == 1
    assert not np.array_equal(panel._image_item.image, shown_before)

    # Caption: base key plus the per-frame defocus (1e-6 m renders as µm).
    caption = panel._caption_label.text()
    assert "focal-series-test" in caption
    assert "defocus" in caption
    assert "1.00 µm" in caption

    # Right arrow steps too (the panel takes keyboard focus).
    with qtbot.waitSignal(panel.frame_changed, timeout=2000) as keyed:
        qtbot.keyClick(panel, Qt.Key.Key_Right)
    assert keyed.args == [2, frames[2].metadata]
    assert "1.50 µm" in panel._caption_label.text()

    # A single frame hides the navigator entirely.
    panel.set_frame(frames[0].data, frames[0].metadata)
    assert not panel._nav.isVisible()
    assert panel._caption_label.text() == "focal-series-test"


def test_image_panel_selection_click_and_toggle(qtbot) -> None:
    panel = ImagePanel("Primary")
    qtbot.addWidget(panel)
    panel.resize(240, 240)
    panel.show()
    qtbot.waitExposed(panel)

    with qtbot.waitSignal(panel.selected_clicked, timeout=2000):
        qtbot.mouseClick(panel, Qt.MouseButton.LeftButton)

    assert not panel.is_selected
    panel.set_selected(True)
    assert panel.is_selected
    panel.set_selected(False)
    assert not panel.is_selected


# ------------------------------------------------------------------- LogPanel


def test_log_panel_is_bounded(qtbot) -> None:
    panel = LogPanel()
    qtbot.addWidget(panel)

    now = datetime.now(UTC)
    for i in range(1200):
        panel.append_event(
            Event(time=now, source="test", kind="command", payload={"name": f"cmd-{i}"})
        )
    assert panel._view.blockCount() <= 1001
    text = panel._view.toPlainText()
    assert "cmd-1199" in text  # newest survives
    assert not any(line.endswith(" cmd-0") for line in text.splitlines())  # oldest rolled out


# -------------------------------------------------------------- MetadataPanel


def test_metadata_panel_populates_and_clears(qtbot) -> None:
    panel = MetadataPanel()
    qtbot.addWidget(panel)

    panel.show_metadata(_metadata())
    tree = panel._tree
    assert tree.topLevelItemCount() > 0
    (stage_item,) = tree.findItems("Stage", Qt.MatchFlag.MatchExactly, 0)
    assert stage_item.childCount() == 5  # x, y, z, alpha, beta

    panel.show_metadata(None)
    assert tree.topLevelItemCount() == 0


# -------------------------------------------------------- ConsoleWindow (e2e)


@pytest.fixture()
def console(qtbot, tmp_path: Path) -> ConsoleWindow:
    config = SiteConfig(
        name="qtui-twin",
        backend=TwinBackendConfig(seed=3, particle_count=60),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    return window


def _wait_run_terminal(qtbot, window: ConsoleWindow) -> None:
    assert window._active_run_id is not None  # the run really started
    qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)


def test_console_passes_site_survey_contract_to_engine(qtbot, tmp_path: Path) -> None:
    config = SiteConfig(
        name="survey-console",
        backend=TwinBackendConfig(seed=3),
        data=DataConfig(root=tmp_path / "outputs"),
        survey=SurveyContract.for_testing(),
    )
    window = ConsoleWindow(
        config,
        recipes={_ContractRequiredConsoleNoop.name: _ContractRequiredConsoleNoop},
    )
    qtbot.addWidget(window)
    try:
        window._start_run(_ContractRequiredConsoleNoop.name, {})
        _wait_run_terminal(qtbot, window)
        assert window._run_panel._status.text() == "Finished"
    finally:
        window.close()


def test_console_refuses_required_recipe_before_start_effects(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = SiteConfig(
        name="contract-free-console",
        backend=TwinBackendConfig(seed=3),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    window = ConsoleWindow(
        config,
        recipes={_ContractRequiredConsoleNoop.name: _ContractRequiredConsoleNoop},
    )
    qtbot.addWidget(window)
    effects: list[str] = []
    monkeypatch.setattr(
        window._microscope,
        "get_optical_mode",
        lambda: (effects.append("get_optical_mode"), OpticalMode.STEM)[1],
    )
    monkeypatch.setattr(
        window, "_stop_live_view", lambda: effects.append("stop_live_view")
    )
    monkeypatch.setattr(
        window._microscope,
        "release_scan_generator",
        lambda: (effects.append("release_scan_generator"), 0)[1],
    )
    monkeypatch.setattr(
        window._microscope,
        "set_live_sink",
        lambda sink: effects.append("set_live_sink"),
    )

    try:
        window._start_run(_ContractRequiredConsoleNoop.name, {})
        assert effects == []
        assert window._active_run_id is None
        assert "requires a survey contract" in window._run_panel._status.text()
        assert window._instrument_panel._defocus.isEnabled()
    finally:
        if window._active_run_id is not None:
            qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)
        window.close()


def test_console_end_to_end_on_twin(qtbot, console: ConsoleWindow) -> None:
    # Default session (no session file): one workspace, two tiled panels.
    workspace = console._workspace_tabs.current_workspace()
    assert len(workspace.panels()) == 2

    console._start_run("single_haadf", {"size_px": 64, "dwell_time_s": 2e-7})
    _wait_run_terminal(qtbot, console)

    # Run results land on the run's allocated panel, which becomes selected.
    selected = workspace.selected_panel()
    assert selected.shown_key is not None
    assert selected.image_panel._image_item.image is not None
    assert selected.metadata_view._tree.topLevelItemCount() > 0  # the window's own ⓘ inspector
    assert console._results_panel._list.count() >= 1
    assert console._log_panel._view.toPlainText().strip() != ""
    assert console._lamp.objectName() == "lampReady"

    # Second run: autofocus succeeds and reports a human-scaled defocus.
    console._start_run("autofocus_hill_climb", {"size_px": 64, "max_iterations": 12})
    _wait_run_terminal(qtbot, console)

    assert console._run_panel._status.text() == "Finished"
    assert console._lamp.objectName() == "lampReady"
    summary = "; ".join(
        f"{label}: {value}" for label, value in console._run_panel.summary_rows()
    )
    assert re.search(r"Best defocus: -?\d+(\.\d+)? (nm|µm|mm)", summary), summary

    # Theme round trip must not raise on any panel.
    console.apply_console_theme(True)
    console.apply_console_theme(False)

    console.close()


def test_console_run_start_reclaims_the_scan_generator(qtbot, console: ConsoleWindow) -> None:
    """A run must sweep orphaned scan tasks the console has no handle to.

    _stop_live_view only stops a live view this console started; a task left
    by a dead session holds the exclusive generator invisibly and every
    acquisition in the run would fail.
    """
    calls: list[int] = []
    original = console._microscope.release_scan_generator

    def counting_release() -> int:
        calls.append(1)
        return original()

    console._microscope.release_scan_generator = counting_release  # type: ignore[method-assign]
    console._start_run("single_haadf", {"size_px": 64, "dwell_time_s": 2e-7})
    assert calls, "run start must reclaim the scan generator before acquiring"
    _wait_run_terminal(qtbot, console)
    console.close()


def test_console_map_mode_run_builds_a_survey_map(qtbot, tmp_path: Path) -> None:
    """A map_mode recipe opens a fresh one-panel workspace and stitches every
    completed frame into a growing world-anchored map (the operator's ask:
    sparse frames first, gradually a map)."""
    config = SiteConfig(
        name="qtui-half-grid",
        backend=TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2),
        data=DataConfig(root=tmp_path / "outputs"),
        survey=SurveyContract.for_testing(radius_m=2e-3),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    tabs_before = len(window._workspace_tabs.workspaces())
    window._microscope.set_field_of_view(22.4e-6)

    window._start_run(
        "find_carrier_edge", {"step_m": 150e-6, "max_frames": 60, "size_px": 64}
    )
    assert window._map is not None, "a map session must open with the run"
    map_panel = window._map_target
    assert map_panel is not None
    assert len(window._workspace_tabs.workspaces()) == tabs_before + 1
    assert len(window._workspace_tabs.current_workspace().panels()) == 1

    _wait_run_terminal(qtbot, window)

    # Session frozen at run end; every completed frame stays on the world
    # view as its own placed tile — no dense canvas, no growth cap to lose
    # frames to.
    assert window._map is None
    assert map_panel.image_panel.world_tile_count > 1
    # And the map is banked as a world-scaled SVG sidecar, not a giant frame.
    svgs = list((tmp_path / "outputs" / "acquisitions").glob("survey-map-*.svg"))
    assert len(svgs) == 1
    root = ET.fromstring(svgs[0].read_bytes())
    images = root.findall("{http://www.w3.org/2000/svg}image")
    assert len(images) == map_panel.image_panel.world_tile_count
    assert int(root.get("data-frames")) == len(images)
    assert not [
        key
        for key in window._datastore.list_keys(archival_only=True)
        if key.startswith("survey-map")
    ]
    window.close()


def test_survey_map_is_banked_on_any_ending(qtbot, tmp_path: Path) -> None:
    """A manually stopped or crashed run must still bank its map — the runs
    the algorithm fumbles are exactly the ones worth reviewing later."""
    from autoacem.qtui.map_canvas import MapCanvas

    config = SiteConfig(
        name="qtui-map-bank",
        backend=TwinBackendConfig(seed=3),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    survey_map = MapCanvas()
    survey_map.place(np.full((32, 32), 7.0), 0.0, 0.0, 22.4e-6)
    window._map = survey_map
    window._map_target = None  # panel already gone — the save must not care
    window._end_map_session()

    acquisitions = tmp_path / "outputs" / "acquisitions"
    svgs = list(acquisitions.glob("survey-map-*.svg"))
    assert len(svgs) == 1
    root = ET.fromstring(svgs[0].read_bytes())
    assert root.get("data-frames") == "1"
    (image,) = root.findall("{http://www.w3.org/2000/svg}image")
    assert float(image.get("width")) == pytest.approx(22.4)  # um, the full FOV
    # The giant dense composite frame is gone for good — no survey-map h5 key.
    assert not [
        key
        for key in window._datastore.list_keys(archival_only=True)
        if key.startswith("survey-map")
    ]
    # Ending twice must not bank twice.
    window._end_map_session()
    assert len(list(acquisitions.glob("survey-map-*.svg"))) == 1
    window.close()


def test_console_live_view_paints_partials_then_archived_frame(qtbot, tmp_path: Path) -> None:
    """A paced twin streams partial frames into the run's target panel."""
    config = SiteConfig(
        name="qtui-twin-live",
        backend=TwinBackendConfig(seed=3, particle_count=60, time_scale=0.05),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)

    workspace = window._workspace_tabs.current_workspace()
    target = workspace.selected_panel()
    fractions: list[float] = []
    live_captions: list[str] = []
    original_show_live = target.image_panel.show_live

    def recording_show_live(data: np.ndarray, info: dict) -> None:
        fractions.append(float(info["fraction"]))
        original_show_live(data, info)
        live_captions.append(target.image_panel._caption_label.text())

    target.image_panel.show_live = recording_show_live  # type: ignore[method-assign]

    window._start_run("single_haadf", {"size_px": 64, "dwell_time_s": 2e-7})
    _wait_run_terminal(qtbot, window)

    # The target panel repainted at least twice during the run, ending complete.
    assert len(fractions) >= 2
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0
    assert all(caption.startswith("scanning") for caption in live_captions)

    # Final state: the archived frames with the normal key caption, sink cleared.
    assert target.shown_key is not None
    assert target.image_panel._image_item.image is not None
    assert "scanning" not in target.image_panel._caption_label.text()
    assert window._live_target is None
    assert window._microscope._live_sink is None
    assert window._lamp.objectName() == "lampReady"

    window.close()


def test_results_panel_lists_archival_only_with_captions(qtbot, tmp_path: Path) -> None:
    from autoacem.data.store import DataStore
    from autoacem.qtui.panels import ResultsPanel

    store = DataStore(tmp_path)
    md = _metadata()
    real = store.put_frames(
        "single-haadf", [Frame(data=_frame_data(), metadata=md)], archival=True
    )
    store.put_frames(
        "autofocus-probe", [Frame(data=_frame_data(), metadata=md)], archival=False
    )
    panel = ResultsPanel()
    qtbot.addWidget(panel)
    panel.refresh(store)
    # Ephemeral probe frames stay out of the gallery; the real result carries
    # a human caption (prefix + time), the full key in its tooltip.
    assert panel._list.count() == 1
    item = panel._list.item(0)
    assert item.data(Qt.ItemDataRole.UserRole) == real
    assert item.text().startswith("single-haadf\n")
    assert item.toolTip() == real


def test_console_minimum_height_fits_a_laptop_screen(qtbot, console) -> None:
    """A maximized window cannot shrink below its minimum size.

    The right dock column stacks Column + Instrument + Metadata + Log; with
    the instrument form rigid its 800+ px minimum pushed the whole window
    past 1400 px, so "maximized" overflowed the screen. The instrument dock
    scrolls instead of dictating the window. The bound is a 1080p display's
    available height.
    """
    assert console.minimumSizeHint().height() <= 1000


# ---------------------------------------------------------------- positions


def _teeth_positions_result():
    from autoacem.recipes import FindCarrierTeeth
    from autoacem.recipes.engine import RecipeResult

    now = utc_now()
    return RecipeResult(
        recipe=FindCarrierTeeth.name,
        started_at=now,
        finished_at=now,
        succeeded=True,
        data_keys=["teeth-series"],
        summary={
            "main_edge_fit": {"anchor": {"x": -250e-6, "y": -53e-6}},
            "teeth": [
                {
                    "departure_root": {"x": -280e-6, "y": -60e-6},
                    "return_root": {"x": -220e-6, "y": -46e-6},
                }
            ],
        },
    )


def test_positions_panel_lists_goto_and_delete(qtbot) -> None:
    """The saved-position registry: list, drive-to, forget."""
    from autoacem.positions import SavedPosition
    from autoacem.qtui.panels import PositionsPanel

    first = SavedPosition(
        label="edge anchor", x_m=-450e-6, y_m=12e-6, kind="edge_anchor",
        recipe="find_carrier_edge", data_key="k", saved_at=utc_now(),
    )
    second = SavedPosition(
        label="lamella: tooth 1 departure flank", x_m=-281e-6, y_m=27e-6,
        kind="lamella", recipe="inspect_flanks", data_key="k2", saved_at=utc_now(),
    )
    panel = PositionsPanel()
    qtbot.addWidget(panel)
    panel.refresh([first, second])
    assert panel._list.count() == 2
    assert "edge anchor" in panel._list.item(0).text()
    assert "-450.0" in panel._list.item(0).text()

    chosen: list = []
    panel.goto_requested.connect(chosen.append)
    panel._list.setCurrentRow(1)
    panel._goto_button.click()
    assert [p.position_id for p in chosen] == [second.position_id]

    dropped: list = []
    panel.delete_requested.connect(dropped.append)
    panel._delete_button.click()
    assert [p.position_id for p in dropped] == [second.position_id]


def test_console_banks_positions_when_a_recipe_finishes(qtbot, console) -> None:
    """Every completed rung banks its important points; the registry persists."""
    from autoacem.positions import PositionStore

    console._finish_succeeded(_teeth_positions_result())

    assert console._positions_panel._list.count() == 3  # anchor + two roots
    reloaded = PositionStore(console._position_store.path)
    assert [p.label for p in reloaded.list()] == [
        "carrier line anchor",
        "tooth 1 departure root",
        "tooth 1 return root",
    ]


def test_console_goto_drives_the_stage_and_refuses_unsafe_or_busy(qtbot, console) -> None:
    """Clicking Go to is a real stage move, with the same care as any move."""
    console._finish_succeeded(_teeth_positions_result())
    panel = console._positions_panel
    panel._list.setCurrentRow(1)  # tooth 1 departure root
    panel._goto_button.click()
    stage = console._microscope.get_stage()
    assert stage.x == pytest.approx(-280e-6)
    assert stage.y == pytest.approx(-60e-6)

    # Out of declared travel: refused, stage untouched, reason shown.
    from autoacem.positions import SavedPosition

    console._position_store.add(
        SavedPosition(
            label="beyond travel", x_m=1.0, y_m=0.0, kind="manual",
            recipe=None, data_key=None, saved_at=utc_now(),
        )
    )
    console._refresh_positions()
    panel._list.setCurrentRow(panel._list.count() - 1)
    panel._goto_button.click()
    assert console._microscope.get_stage().x == pytest.approx(-280e-6)
    assert "travel" in console.statusBar().currentMessage()

    # While a run owns the instrument the move is refused outright.
    console._active_run_id = "fake-run"
    try:
        panel._list.setCurrentRow(0)
        panel._goto_button.click()
        assert console._microscope.get_stage().x == pytest.approx(-280e-6)
    finally:
        console._active_run_id = None


def test_console_banks_the_current_stage_position_under_a_chosen_name(
    qtbot, console, monkeypatch
) -> None:
    """The operator parks somewhere worth remembering and names it."""
    from PySide6.QtWidgets import QInputDialog

    console._microscope.move_stage(StagePosition(x=123e-6, y=-45e-6))
    monkeypatch.setattr(
        QInputDialog, "getText", staticmethod(lambda *a, **k: ("the good spot", True))
    )
    console._positions_panel._bank_button.click()

    banked = console._position_store.list()
    assert [p.label for p in banked] == ["the good spot"]
    assert banked[0].kind == "manual"
    assert banked[0].x_m == pytest.approx(123e-6)
    assert banked[0].y_m == pytest.approx(-45e-6)

    # Cancelling the dialog banks nothing.
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("", False)))
    console._positions_panel._bank_button.click()
    assert len(console._position_store.list()) == 1


def test_console_renames_a_banked_position(qtbot, console, monkeypatch) -> None:
    """Labels are the operator's notes; every entry can be renamed in place."""
    from PySide6.QtWidgets import QInputDialog

    console._finish_succeeded(_teeth_positions_result())
    panel = console._positions_panel
    panel._list.setCurrentRow(1)
    monkeypatch.setattr(
        QInputDialog, "getText", staticmethod(lambda *a, **k: ("weld here", True))
    )
    panel._rename_button.click()

    labels = [p.label for p in console._position_store.list()]
    assert "weld here" in labels
    assert "tooth 1 departure root" not in labels
    assert "weld here" in panel._list.item(1).text()


def test_image_panel_marks_a_stage_point_inside_its_frame(qtbot) -> None:
    """Selecting a saved position shows WHERE it is on the shown frame."""
    md = _metadata()  # stage (0, 0), fov 64 * 2e-9 = 128 nm
    panel = ImagePanel("micrograph")
    qtbot.addWidget(panel)
    panel.set_frames([Frame(data=_frame_data(), metadata=md)])

    assert panel.mark_stage_point(32e-9, -16e-9) is True
    xs, ys = panel._stage_marker.getData()
    assert xs[0] == pytest.approx((32e-9 / 128e-9 + 0.5) * 63)
    assert ys[0] == pytest.approx((-16e-9 / 128e-9 + 0.5) * 63)
    assert panel._stage_marker.isVisible()

    # A point outside the frame is not silently drawn at a clamped pixel.
    assert panel.mark_stage_point(90e-9, 0.0) is False
    assert not panel._stage_marker.isVisible()


def test_gallery_click_allocates_a_panel_never_overwrites(qtbot, console) -> None:
    console._start_run("single_haadf", {"size_px": 32, "dwell_time_s": 2e-7})
    _wait_run_terminal(qtbot, console)
    workspace = console._workspace_tabs.current_workspace()
    holder = workspace.selected_panel()
    shown_key = holder.shown_key
    assert shown_key is not None

    console._show_key(shown_key)  # reopen the same key from the gallery
    target = workspace.selected_panel()
    # The doctrine holds for the archive browser too: the panel already
    # holding data is untouched; the reopened data landed on a fresh panel.
    assert target is not holder
    assert target.shown_key == shown_key
    assert holder.shown_key == shown_key


def test_every_window_can_summon_atomic_engineering(qtbot, console: ConsoleWindow) -> None:
    seen = []
    console._workspace_tabs.engineer_requested.connect(seen.append)
    workspace = console._workspace_tabs.current_workspace()
    panel = workspace.panels()[0]
    panel._engineer_button.click()
    assert seen == [panel]
    assert panel._engineer_button.toolTip() == "Atomic engineering on this frame"
    # A workspace added later is wired the same way.
    later = console._workspace_tabs.add_workspace("later")
    later.panels()[0]._engineer_button.click()
    assert seen[-1] is later.panels()[0]


def test_console_instrument_dock_locks_during_run_and_resyncs(
    qtbot, console: ConsoleWindow
) -> None:
    """The manual controls lock while the worker thread owns the instrument,
    then unlock and re-read state the run kept (autofocus keeps defocus)."""
    panel = console._instrument_panel
    assert panel._defocus.value() == pytest.approx(1000.0)  # twin starts at 1 µm

    console._start_run(
        "autofocus_hill_climb",
        {
            "size_px": 32,
            "dwell_time_s": 2e-7,
            "initial_step_m": 5e-7,
            "min_step_m": 1e-7,
            "max_iterations": 12,
        },
    )
    assert not panel._defocus.isEnabled()
    assert panel._status.text() == "Run in progress — controls locked"
    _wait_run_terminal(qtbot, console)

    assert panel._defocus.isEnabled()
    assert panel._status.text() == ""
    # Autofocus declares keep_on_success={"defocus_m"}: the dock must show the
    # found focus, not the stale pre-run value.
    assert panel._defocus.value() == pytest.approx(
        console._microscope.get_defocus() / 1e-9
    )
    assert abs(panel._defocus.value()) < 1000.0


def test_console_live_view_starts_stops_and_yields_to_a_run(qtbot, tmp_path: Path) -> None:
    """The free-running live view is the operator's, and a run takes it back.

    The scan generator is exclusive, so a live view left running when a recipe
    starts would make every acquisition in that run fail with a vendor error.
    The console stops it instead.
    """
    config = SiteConfig(
        name="qtui-live-view",
        backend=TwinBackendConfig(seed=5, particle_count=20),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)

    # Operator turns it on: the adapter streams and a panel is aimed at it.
    window._on_live_view_requested(True)
    qtbot.waitUntil(lambda: window._microscope.is_live_view_running(), timeout=5000)
    assert window._live_view_target is not None

    # Operator turns it off: the scan generator is released.
    window._on_live_view_requested(False)
    qtbot.waitUntil(lambda: not window._microscope.is_live_view_running(), timeout=5000)
    assert window._live_view_target is None

    # On again, then a run starts — the run must take the generator back.
    window._on_live_view_requested(True)
    qtbot.waitUntil(lambda: window._microscope.is_live_view_running(), timeout=5000)
    window._start_run("single_haadf", {"size_px": 32, "dwell_time_s": 2e-7})
    assert not window._microscope.is_live_view_running()
    assert window._live_view_target is None
    _wait_run_terminal(qtbot, window)


# ------------------------------------------------------- engineering overlay


def _press(panel: ImagePanel, x: float, y: float, kind=None):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    kind = kind or QMouseEvent.Type.MouseButtonPress
    at = QPointF(x, y)
    return QMouseEvent(
        kind,
        at,
        at,  # global position: the viewport is what maps the click, not the screen
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )


def test_image_panel_reports_gestures_in_frame_fractions_and_draws_overlays(qtbot) -> None:
    from PySide6.QtGui import QMouseEvent

    from autoacem.engineering import Shape
    from autoacem.qtui.engineering_geometry import Click, Drag, Hit

    panel = ImagePanel("micrograph")
    qtbot.addWidget(panel)
    panel.resize(240, 240)
    panel.show()
    qtbot.waitExposed(panel)
    panel.set_frame(_frame_data(), _metadata(size_px=64))
    viewport = panel._glw.viewport()
    cx, cy = viewport.width() / 2.0, viewport.height() / 2.0

    # No tool, no overlay: a click is a selection, nothing else.
    assert not panel.eventFilter(viewport, _press(panel, cx, cy))

    panel.set_tool("points")
    assert panel.tool == "points"
    with qtbot.waitSignal(panel.overlay_gesture, timeout=2000) as got:
        assert panel.eventFilter(viewport, _press(panel, cx, cy))  # swallowed: no pan
    click = got.args[0]
    assert isinstance(click, Click) and abs(click.u) < 0.1 and abs(click.v) < 0.1

    # A region is a drag: press, move, release.
    panel.set_tool("region")
    gestures = []
    panel.overlay_gesture.connect(gestures.append)
    panel.eventFilter(viewport, _press(panel, cx - 40, cy - 40))
    panel.eventFilter(viewport, _press(panel, cx, cy, QMouseEvent.Type.MouseMove))
    panel.eventFilter(
        viewport, _press(panel, cx + 40, cy + 20, QMouseEvent.Type.MouseButtonRelease)
    )
    drags = [g for g in gestures if isinstance(g, Drag)]
    assert drags and not drags[0].done and drags[-1].done
    assert drags[-1].u0 < drags[-1].u1 and drags[-1].v0 < drags[-1].v1

    # Enter finishes, Escape cancels, Delete and Ctrl+Z are reported.
    gestures.clear()
    qtbot.keyClick(panel, Qt.Key.Key_Return)
    qtbot.keyClick(panel, Qt.Key.Key_Escape)
    qtbot.keyClick(panel, Qt.Key.Key_Delete)
    qtbot.keyClick(panel, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert [type(g).__name__ for g in gestures] == ["Finish", "Cancel", "DeleteSelected", "Undo"]

    # Overlays: editable shows vertex handles; a click on a vertex is a Hit.
    shape = Shape(kind="points", vertices=((0.0, 0.0),))
    panel.set_tool(None)
    panel.set_overlay([shape], style="editable", selected=shape.shape_id)
    assert panel.overlay_shapes == (shape,)
    assert panel._overlay_vertices.isVisible()
    gestures.clear()
    assert panel.eventFilter(viewport, _press(panel, cx, cy))
    assert gestures and isinstance(gestures[0], Hit) and gestures[0].shape_id == shape.shape_id
    panel.set_overlay([shape], style="witness")
    assert panel._overlay_vertices.isVisible()
    assert not panel.eventFilter(viewport, _press(panel, cx, cy))  # witness is not editable
    panel.set_overlay(None)
    assert not panel._overlay_vertices.isVisible() and panel.overlay_shapes == ()

    # A new frame clears the overlay; the controller re-supplies it on frame_changed.
    panel.set_overlay([shape])
    panel.set_frame(_frame_data(seed=3), _metadata())
    assert panel.overlay_shapes == ()
    assert panel.current_frame is not None and panel.current_frame.metadata is not None


def _overlay_panel(qtbot) -> ImagePanel:
    """A shown 240x240 panel over a 64 px frame, ready for overlay gestures."""
    panel = ImagePanel("micrograph")
    qtbot.addWidget(panel)
    panel.resize(240, 240)
    panel.show()
    qtbot.waitExposed(panel)
    panel.set_frame(_frame_data(), _metadata(size_px=64))
    return panel


def _viewport_at(panel: ImagePanel, u: float, v: float) -> tuple[float, float]:
    """Where in the viewport a frame fraction lands — the inverse of _fraction_at."""
    from PySide6.QtCore import QPointF

    from autoacem.qtui.engineering_geometry import fraction_to_pixel

    rows, cols = panel._data.shape[:2]
    x_px, y_px = fraction_to_pixel(u, v, cols, rows)
    at = panel._glw.mapFromScene(panel._view.mapViewToScene(QPointF(x_px, y_px)))
    return float(at.x()), float(at.y())


def test_image_panel_draws_shape_outlines_and_never_accumulates_them(qtbot) -> None:
    from autoacem.engineering import Shape

    panel = _overlay_panel(qtbot)
    box = Shape(kind="region", vertices=((-0.25, -0.25), (0.25, 0.25)))

    panel.set_overlay([box], style="plain")
    assert len(panel._overlay_lines) == 1
    assert panel._overlay_lines[0].isVisible()
    xs, ys = panel._overlay_lines[0].getData()
    assert list(xs) == [16.0, 48.0, 48.0, 16.0, 16.0]  # the box, closed, in frame pixels
    assert list(ys) == [16.0, 16.0, 48.0, 48.0, 16.0]

    # Re-supplying the same overlay redraws it; the items must not pile up.
    panel.set_overlay([box], style="witness", selected=box.shape_id)
    assert len(panel._overlay_lines) == 1
    path = Shape(kind="path", vertices=((-0.3, 0.0), (0.0, 0.1), (0.3, 0.0)))
    panel.set_overlay([box, path], selected=path.shape_id)
    assert len(panel._overlay_lines) == 2
    panel.set_overlay(None)
    assert panel._overlay_lines == []
    assert not panel._overlay_vertices.isVisible()


def test_image_panel_keeps_a_vertex_drag_across_the_controller_s_redraw(qtbot) -> None:
    from PySide6.QtGui import QMouseEvent

    from autoacem.engineering import Shape
    from autoacem.qtui.engineering_geometry import Hit, VertexDrag

    panel = _overlay_panel(qtbot)
    viewport = panel._glw.viewport()
    cx, cy = viewport.width() / 2.0, viewport.height() / 2.0
    shape = Shape(kind="points", vertices=((0.0, 0.0),))
    gestures = []
    panel.overlay_gesture.connect(gestures.append)
    panel.set_overlay([shape], "editable", selected=shape.shape_id)

    assert panel.eventFilter(viewport, _press(panel, cx, cy))  # grabbed the vertex
    assert isinstance(gestures[0], Hit)

    def drag_to(x: float, kind=None) -> VertexDrag:
        gestures.clear()
        assert panel.eventFilter(viewport, _press(panel, x, cy, kind))  # swallowed: no pan
        assert len(gestures) == 1
        assert isinstance(gestures[0], VertexDrag)
        assert gestures[0].shape_id == shape.shape_id
        return gestures[0]

    first = drag_to(cx + 10, QMouseEvent.Type.MouseMove)
    assert not first.done

    # What the controller does inside that emit: move the vertex, repaint the
    # overlay on this very panel. The finger has not let go of it.
    moved = shape.model_copy(update={"vertices": ((first.u, first.v),)})
    panel.set_overlay([moved], "editable", selected=moved.shape_id)

    assert not drag_to(cx + 20, QMouseEvent.Type.MouseMove).done
    assert drag_to(cx + 20, QMouseEvent.Type.MouseButtonRelease).done


def test_image_panel_forgets_a_gesture_whose_release_never_arrives(qtbot) -> None:
    from PySide6.QtGui import QMouseEvent

    from autoacem.engineering import Shape
    from autoacem.qtui.engineering_geometry import Hit

    panel = _overlay_panel(qtbot)
    viewport = panel._glw.viewport()
    cx, cy = viewport.width() / 2.0, viewport.height() / 2.0
    shape = Shape(kind="points", vertices=((0.0, 0.0),))
    gestures = []
    panel.overlay_gesture.connect(gestures.append)

    def grab_the_vertex() -> None:
        panel.set_overlay([shape], selected=shape.shape_id)
        gestures.clear()
        assert panel.eventFilter(viewport, _press(panel, cx, cy))
        assert isinstance(gestures[0], Hit)

    def moving_is_no_longer_a_drag() -> None:
        gestures.clear()
        move = _press(panel, cx + 20, cy, QMouseEvent.Type.MouseMove)
        assert not panel.eventFilter(viewport, move)  # not swallowed: the view may pan
        assert gestures == []

    # A new frame arrives mid-drag: the grabbed vertex is on a picture that is gone.
    grab_the_vertex()
    panel.set_frame(_frame_data(seed=5), _metadata())
    moving_is_no_longer_a_drag()

    # The controller withdraws the overlay mid-drag.
    grab_the_vertex()
    panel.set_overlay(None)
    moving_is_no_longer_a_drag()

    # And a tool re-armed mid-drag drops the box drag it interrupted.
    panel.set_tool("region")
    assert panel.eventFilter(viewport, _press(panel, cx - 20, cy - 20))
    panel.set_tool("points")
    moving_is_no_longer_a_drag()


def test_overlay_draws_a_region_s_pixel_grid_and_count_and_a_path_s_arrows(qtbot) -> None:
    """What the pitch actually costs, drawn where the operator drew the box."""
    import math

    import pyqtgraph as pg

    from autoacem.engineering import Shape
    from autoacem.qtui.engineering_geometry import MARKER_CAP

    panel = _overlay_panel(qtbot)
    box = Shape(kind="region", vertices=((-0.25, -0.25), (0.25, 0.25)), pitch_m=1e-9)

    def extras(kind) -> list:
        return [item for item in panel._overlay_extras if isinstance(item, kind)]

    # Half of a 20 nm field on a 1 nm pitch: a 20 px raster, cropped to 10 x 10.
    panel.set_overlay([box], "plain", fov_m=2e-8)
    assert len(extras(pg.ScatterPlotItem)) == 1
    assert len(extras(pg.ScatterPlotItem)[0].getData()[0]) == 100
    assert extras(pg.TextItem)[0].toPlainText() == "10 × 10 = 100 px · hardware scan"

    # No field of view given: the shown frame's own metadata says 128 nm, and
    # the grid it asks for is thinned to the marker cap but still counted whole.
    panel.set_overlay([box], "plain")
    assert extras(pg.TextItem)[0].toPlainText() == "64 × 64 = 4096 px · hardware scan"
    assert 0 < len(extras(pg.ScatterPlotItem)[0].getData()[0]) <= MARKER_CAP

    # Turned off the frame axes, the same box is parked over pixel by pixel.
    panel.set_overlay([box.model_copy(update={"angle_rad": 0.3})], "plain", fov_m=2e-8)
    assert extras(pg.TextItem)[0].toPlainText().endswith(" px · parks")

    # Too dense to count row by row: the number is the bounding grid, an
    # over-estimate, and it is written as one rather than passed off as exact.
    dense = box.model_copy(update={"angle_rad": 0.3, "pitch_m": 2e-10})
    panel.set_overlay([dense], "plain", fov_m=1e-4)
    label = extras(pg.TextItem)[0].toPlainText()
    assert label.startswith("≥") and label.endswith(" px · parks")

    # A quarter turn that carries the box off the field has no grid and no
    # count — the outline still shows the true box, and the paint does not
    # raise on the way past it.
    off = Shape(
        kind="region", vertices=((0.2, -0.3), (0.5, 0.3)), angle_rad=math.pi / 2, pitch_m=1e-9
    )
    panel.set_overlay([off], "plain", fov_m=2e-8)
    assert extras(pg.TextItem) == [] and extras(pg.ScatterPlotItem) == []
    assert panel._overlay_lines  # the box itself is still drawn where it is

    # A path wears one arrowhead per segment, pointing the way the beam walks.
    path = Shape(kind="path", vertices=((-0.3, 0.0), (0.0, 0.1), (0.3, 0.0)))
    panel.set_overlay([path, box], "plain", fov_m=2e-8)
    assert len(extras(pg.ArrowItem)) == 2

    # And none of it accumulates: a redraw clears everything it drew.
    panel.set_overlay([path, box], "plain", fov_m=2e-8)
    assert len(extras(pg.ArrowItem)) == 2
    panel.set_overlay(None)
    assert panel._overlay_extras == [] and panel._overlay_lines == []


def test_image_panel_turns_a_region_by_its_rotation_grip(qtbot) -> None:
    import math

    from PySide6.QtGui import QMouseEvent

    from autoacem.engineering import Shape
    from autoacem.qtui.engineering_geometry import RotateDrag

    panel = _overlay_panel(qtbot)
    viewport = panel._glw.viewport()
    box = Shape(kind="region", vertices=((-0.2, -0.2), (0.2, 0.2)))
    panel.set_overlay([box], "editable", selected=box.shape_id, fov_m=2e-8)
    assert panel._rotate_handle is not None
    shape_id, hu, hv, cu, cv = panel._rotate_handle
    assert shape_id == box.shape_id
    assert (cu, cv) == (0.0, 0.0) and hu == pytest.approx(0.0) and hv < -0.2  # above the box

    gestures = []
    panel.overlay_gesture.connect(gestures.append)
    assert panel.eventFilter(viewport, _press(panel, *_viewport_at(panel, hu, hv)))
    assert gestures == []  # taking hold of the grip is not yet a rotation

    at = _viewport_at(panel, 0.3, 0.0)  # a quarter turn: the grip swung to the right
    assert panel.eventFilter(viewport, _press(panel, *at, QMouseEvent.Type.MouseMove))
    assert isinstance(gestures[-1], RotateDrag) and not gestures[-1].done
    assert gestures[-1].shape_id == box.shape_id
    assert gestures[-1].angle_rad == pytest.approx(math.pi / 2, abs=0.05)
    assert panel.eventFilter(viewport, _press(panel, *at, QMouseEvent.Type.MouseButtonRelease))
    assert gestures[-1].done and gestures[-1].angle_rad == pytest.approx(math.pi / 2, abs=0.05)

    # Nobody edits a witness, and an unselected box has nothing to grab.
    panel.set_overlay([box], "witness", selected=box.shape_id, fov_m=2e-8)
    assert panel._rotate_handle is None
    panel.set_overlay([box], "editable", selected=None, fov_m=2e-8)
    assert panel._rotate_handle is None


def test_params_form_set_values_round_trips_nested_groups(qtbot) -> None:
    from autoacem.recipes.beam_pattern import BeamPattern

    form = ParamsForm(BeamPattern.Params.model_json_schema())
    qtbot.addWidget(form)
    form.set_values(
        {"field_of_view_m": 3e-8, "reference": {"key": "abc", "index": 2}, "unknown_key": 1}
    )
    values = form.values()
    assert values["field_of_view_m"] == pytest.approx(3e-8)
    assert values["reference"] == {"key": "abc", "index": 2}
    assert values["cycles"] == 1  # untouched default


# ---------------------------------------------------------- engineering dock


def _engineering_record():
    from autoacem.engineering import EngineeringRecord, Shape
    from autoacem.observation.records import FrameRef

    return EngineeringRecord(
        label="site A",
        reference=FrameRef(
            key="single-haadf-1", index=0, archival=True, shape=(64, 64), dtype="uint16"
        ),
        field_of_view_m=2e-8,
        shapes=[
            Shape(kind="points", vertices=((0.0, 0.0), (0.1, 0.0)), dwell_s=0.5),
            Shape(
                kind="region",
                vertices=((-0.05, -0.05), (0.05, 0.05)),
                pitch_m=1e-9,
                dwell_s=0.01,
            ),
        ],
        max_exposure_s=3.0,
    )


def test_engineering_panel_shows_the_record_and_edits_the_selected_shape(qtbot) -> None:
    from autoacem.qtui.panels.engineering_panel import EngineeringPanel

    panel = EngineeringPanel()
    qtbot.addWidget(panel)
    # A fresh panel binds nothing, so it offers nothing to act on.
    for button in (
        panel._run_button,
        panel._preview_button,
        panel._comparison_button,
        panel._undo_button,
        panel._delete_button,
    ):
        assert not button.isEnabled()
    assert not panel._cycles_spin.isEnabled() and not panel._label_edit.isEnabled()

    # Listening from before the first refresh: a controller update is not an edit.
    edits = []
    record_edits = []
    panel.shape_params_changed.connect(lambda sid, upd: edits.append((sid, upd)))
    panel.record_params_changed.connect(record_edits.append)

    record = _engineering_record()
    panel.set_binding("on single-haadf-1 · frame 1/1")
    assert panel._binding.text() == "on single-haadf-1 · frame 1/1"
    panel.show_record(record, selected=record.shapes[1].shape_id)
    assert edits == [] and record_edits == []
    assert panel._shape_list.count() == 2
    assert "region" in panel._shape_list.item(1).text()
    assert "4 stops" in panel._shape_list.item(1).text()
    assert panel._shape_list.currentRow() == 1
    assert "6 stops" in panel._footer.text() and "1.04 s" in panel._footer.text()
    assert panel._label_edit.text() == "site A"
    for button in (
        panel._run_button,
        panel._preview_button,
        panel._comparison_button,
        panel._undo_button,
        panel._delete_button,
    ):
        assert button.isEnabled()
    assert panel._cycles_spin.isEnabled() and panel._label_edit.isEnabled()
    assert panel._budget_spin.isEnabled() and panel._blank_check.isEnabled()

    panel._dwell_spin.setValue(250_000.0)  # µs in the dock, seconds in the model
    assert edits[-1][0] == record.shapes[1].shape_id
    assert edits[-1][1]["dwell_s"] == pytest.approx(0.25)
    panel._passes_spin.setValue(3)
    assert edits[-1][1] == {"passes": 3}

    panel._cycles_spin.setValue(2)
    assert record_edits[-1] == {"cycles": 2}

    selected = []
    panel.shape_selected.connect(selected.append)
    settled = len(edits)
    panel._shape_list.setCurrentRow(0)
    assert selected == [record.shapes[0].shape_id]
    assert len(edits) == settled  # re-syncing the editor to row 0 is not an edit

    tools = []
    panel.tool_changed.connect(tools.append)
    panel._tools["path"].click()
    assert tools == ["path"] and panel.tool == "path"
    panel._tools["path"].click()  # a second click disarms
    assert tools == ["path", None] and panel.tool is None
    panel.set_tool("region")  # the controller arming a tool is not the operator
    assert panel.tool == "region" and tools == ["path", None]
    panel.set_tool(None)
    assert panel.tool is None and tools == ["path", None]

    panel.set_drawing_enabled(False)
    assert not panel._tools["points"].isEnabled() and not panel._run_button.isEnabled()
    panel.set_drawing_enabled(True)
    assert panel._run_button.isEnabled()
    settled, settled_records = len(edits), len(record_edits)
    panel.show_record(None, selected=None)
    assert len(edits) == settled and len(record_edits) == settled_records
    assert panel._shape_list.count() == 0 and not panel._run_button.isEnabled()
    for button in (
        panel._preview_button,
        panel._comparison_button,
        panel._undo_button,
        panel._delete_button,
    ):
        assert not button.isEnabled()
    assert not panel._cycles_spin.isEnabled() and not panel._label_edit.isEnabled()
    assert not panel._budget_spin.isEnabled() and not panel._blank_check.isEnabled()


def test_the_editor_has_one_dwell_in_microseconds_and_an_angle_only_for_regions(qtbot) -> None:
    """One exposure per shape, whatever the shape: only its name changes."""
    import math

    from PySide6.QtWidgets import QFormLayout

    from autoacem.qtui.panels.engineering_panel import EngineeringPanel

    panel = EngineeringPanel()
    qtbot.addWidget(panel)
    record = _engineering_record()
    edits = []
    panel.shape_params_changed.connect(lambda sid, upd: edits.append(upd))

    form = panel._editor_form
    labels = [
        form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget().text()
        for row in range(form.rowCount())
        if form.itemAt(row, QFormLayout.ItemRole.LabelRole) is not None
    ]
    assert [text for text in labels if "dwell" in text.lower()] == ["Dwell"]
    assert not hasattr(panel, "_region_dwell_spin")  # the second dwell is gone
    assert not hasattr(panel, "_region_size_spin")  # and so is the raster size

    region = record.shapes[1]
    panel.show_record(record, selected=region.shape_id)
    assert edits == []  # showing a record is not an edit
    assert panel._dwell_label.text() == "Pixel dwell"
    assert panel._dwell_spin.suffix() == " µs"
    assert panel._dwell_spin.value() == pytest.approx(region.dwell_s * 1e6)
    assert panel._angle_spin.isEnabled()
    # A region on the frame's axes is drawn by the scan generator, which
    # rasters: there is no serpentine to choose, and the row says so instead
    # of offering a choice the hardware will not honour.
    assert not panel._scan_type.isEnabled()
    assert "hardware scans raster" in panel._scan_type.toolTip()

    panel._dwell_spin.setValue(4.0)  # "scan it at 4 µs"
    assert edits[-1]["dwell_s"] == pytest.approx(4e-6)
    panel._angle_spin.setValue(45.0)
    assert edits[-1]["angle_rad"] == pytest.approx(math.pi / 4)

    # Turned, it is parked over row by row — and the walk order is the
    # operator's again.
    turned = region.model_copy(update={"angle_rad": math.pi / 4})
    record.replace_shape(turned)
    panel.show_record(record, selected=turned.shape_id)
    assert panel._scan_type.isEnabled()
    assert "hardware scans raster" not in panel._scan_type.toolTip()

    # Points: the same dwell row, but nothing to turn, no pitch, no raster order.
    panel.show_record(record, selected=record.shapes[0].shape_id)
    assert panel._dwell_label.text() == "Dwell"
    assert panel._dwell_spin.isEnabled()
    assert not panel._angle_spin.isEnabled() and not panel._scan_type.isEnabled()
    assert not panel._pitch_spin.isEnabled()


def test_the_record_box_chooses_a_schedule_and_the_records_list_shows_it(qtbot) -> None:
    from autoacem.qtui.panels.engineering_panel import EngineeringPanel

    panel = EngineeringPanel()
    qtbot.addWidget(panel)
    record = _engineering_record()
    record_edits = []
    panel.record_params_changed.connect(record_edits.append)

    panel.show_record(record, selected=None)
    assert panel._schedule_combo.currentText() == "sequential"
    assert record_edits == []  # showing the record's own schedule is not a choice
    panel._schedule_combo.setCurrentText("interleaved")
    assert record_edits[-1] == {"schedule": "interleaved"}

    record.schedule = "interleaved"
    panel.show_records([record], current=None)
    assert "interleaved" in panel._record_list.item(0).text()

    panel.show_record(record, selected=None, editable=False)
    assert not panel._schedule_combo.isEnabled()  # a record that ran is evidence


def test_engineering_panel_lists_records_and_requests_opens(qtbot) -> None:
    from autoacem.qtui.panels.engineering_panel import EngineeringPanel

    panel = EngineeringPanel()
    qtbot.addWidget(panel)
    record = _engineering_record()
    other = _engineering_record()
    other.label = "site B"
    other.state = "done"
    picked = []
    panel.record_selected.connect(picked.append)
    panel.show_records([record, other], current=other.record_id)
    assert picked == []  # selecting the current row for the controller is not a pick
    assert panel._record_list.count() == 2
    assert panel._record_list.currentRow() == 1
    assert "site B" in panel._record_list.item(1).text()
    assert "done" in panel._record_list.item(1).text()

    opened = []
    panel.open_reference_requested.connect(opened.append)
    panel._open_reference_button.click()
    assert opened == [other.record_id]
    deleted = []
    panel.delete_record_requested.connect(deleted.append)
    panel._delete_record_button.click()
    assert deleted == [other.record_id]
    panel._record_list.setCurrentRow(0)
    assert picked == [record.record_id]


# ------------------------------------------- atomic engineering in the console


def _bind_first_window(console: ConsoleWindow, qtbot):
    """Scan one sharp frame, then summon engineering on the window it landed in."""
    console._microscope.set_defocus(0.0)
    console._microscope.set_field_of_view(2e-8)
    console._start_run("single_haadf", {"size_px": 64, "dwell_time_s": 1e-6})
    _wait_run_terminal(qtbot, console)
    panel = console._workspace_tabs.current_workspace().selected_panel()
    assert panel.shown_key is not None
    panel._engineer_button.click()
    return panel


def test_summoning_binds_the_dock_to_that_window_and_frame(qtbot, console: ConsoleWindow) -> None:
    console.show_sidebar("run")  # start elsewhere: summoning must switch the sidebar
    panel = _bind_first_window(console, qtbot)
    # Summoned means the sidebar shows the engineering panel and is not folded.
    assert console._sidebar.current() == "engineering"
    assert console._sidebar_dock.isVisibleTo(console)
    assert console._engineering.bound_panel is panel
    assert console._engineering.bound_ref.key == panel.shown_key
    assert panel.shown_key in console._engineering_panel._binding.text()
    # Selecting another window does not move the binding.
    workspace = console._workspace_tabs.current_workspace()
    other = workspace.split_panel(panel, Qt.Orientation.Horizontal)
    workspace.select(other)
    assert console._engineering.bound_panel is panel
    console.close()


def test_binding_an_ephemeral_frame_archives_it_first(qtbot, console: ConsoleWindow) -> None:
    # A patternable frame: the basis is verified (rotation 0), as every frame
    # the column acquires is — otherwise binding refuses it, rightly.
    metadata = _metadata().model_copy(update={"scan_rotation_rad": 0.0})
    key = console._datastore.put_frames(
        "scratch", [Frame(data=_frame_data(), metadata=metadata)], archival=False
    )
    panel = console._workspace_tabs.current_workspace().selected_panel()
    panel.show_key_frames(key, console._datastore.get_frames(key))
    panel._engineer_button.click()
    bound = console._engineering.bound_ref
    assert bound.key != key and bound.key.startswith("engineering-reference")
    assert bound.archival and panel.shown_key == bound.key
    # The copy is a session result like any other: the archive browser shows it.
    results = console._results_panel._list
    listed = [results.item(i).data(Qt.ItemDataRole.UserRole) for i in range(results.count())]
    assert bound.key in listed
    console.close()


def test_gestures_build_persist_and_edit_shapes(qtbot, console: ConsoleWindow) -> None:
    from autoacem.qtui.engineering_geometry import Click, DeleteSelected, Drag, Finish, Hit, Undo

    panel = _bind_first_window(console, qtbot)
    canvas = panel.image_panel
    dock = console._engineering_panel
    controller = console._engineering

    dock._tools["points"].click()
    assert canvas.tool == "points"
    controller.on_gesture(canvas, Click(0.25, -0.25))
    controller.on_gesture(canvas, Click(0.1, 0.1))
    record = controller.current
    assert len(record.shapes) == 1 and record.shapes[0].vertices == ((0.25, -0.25), (0.1, 0.1))
    assert (console._session.engineering.folder / f"{record.record_id}.json").is_file()
    assert canvas.overlay_shapes == tuple(record.shapes)

    dock._tools["region"].click()
    controller.on_gesture(canvas, Drag(-0.3, -0.3, -0.1, -0.1, done=False))
    assert len(record.shapes) == 1  # a drag in progress is not a shape yet
    controller.on_gesture(canvas, Drag(-0.3, -0.3, -0.1, -0.1, done=True))
    assert len(record.shapes) == 2 and record.shapes[1].kind == "region"
    assert record.shapes[1].dwell_s == record.shapes[0].dwell_s  # inherited

    dock._tools["path"].click()
    controller.on_gesture(canvas, Click(-0.4, 0.4))
    controller.on_gesture(canvas, Finish())
    assert len(record.shapes) == 2  # a one-vertex path is discarded
    controller.on_gesture(canvas, Click(-0.4, 0.4))
    controller.on_gesture(canvas, Click(0.4, 0.4))
    controller.on_gesture(canvas, Finish())
    assert len(record.shapes) == 3 and record.shapes[2].kind == "path"

    controller.on_gesture(canvas, Hit(record.shapes[1].shape_id, None))
    assert controller.selected_shape_id == record.shapes[1].shape_id
    dock._dwell_spin.setValue(300_000.0)
    assert record.shapes[1].dwell_s == pytest.approx(0.3)
    controller.on_gesture(canvas, DeleteSelected())
    assert len(record.shapes) == 2
    controller.on_gesture(canvas, Undo())
    assert len(record.shapes) == 3
    reloaded = type(console._session.engineering)(console._session.engineering.folder)
    assert len(reloaded.get(record.record_id).shapes) == 3

    # Navigating the bound window away suspends drawing and keeps the record;
    # coming back restores it.
    other_key = console._datastore.put_frames(
        "other", [Frame(data=_frame_data(seed=5), metadata=_metadata())]
    )
    panel.show_key_frames(other_key, console._datastore.get_frames(other_key))
    assert "not shown" in dock._binding.text()
    assert canvas.overlay_shapes == ()
    panel.show_key_frames(
        record.reference.key, console._datastore.get_frames(record.reference.key)
    )
    assert "not shown" not in dock._binding.text()
    assert canvas.overlay_shapes == tuple(record.shapes)
    console.close()


def test_running_from_the_dock_witnesses_in_a_new_window_and_records_the_outcome(
    qtbot, console: ConsoleWindow
) -> None:
    from autoacem.qtui.engineering_geometry import Click

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))
    dock._dwell_spin.setValue(200_000.0)
    record = controller.current
    before = len(console._workspace_tabs.current_workspace().panels())

    dock._preview_button.click()
    assert "2 parks" in dock._status.text()
    dock._run_button.click()
    assert record.state == "running"
    assert not dock._tools["points"].isEnabled()
    _wait_run_terminal(qtbot, console)
    assert record.state == "done" and record.run is not None
    assert record.run.witness and record.run.witness[0].key.startswith("pattern-witness")
    assert record.run.stops == 1 and record.run.exposed_s == pytest.approx(0.2)
    assert console._microscope.dose_ledger()["points"] == 1
    panels = console._workspace_tabs.current_workspace().panels()
    # The witness took the workspace's free tile, and no contrast window was
    # opened beside it — an engineering run's story is reference and witness.
    assert len(panels) == before
    witness_panel = next(p for p in panels if p.shown_key == record.run.witness[0].key)
    assert witness_panel is not panel
    assert witness_panel.image_panel.overlay_shapes == tuple(record.shapes)
    assert witness_panel.image_panel._overlay_style == "witness"
    # The reference window keeps an overlay — the successor draft's now, which
    # carries the same geometry under new shape identities.
    assert [s.vertices for s in panel.image_panel.overlay_shapes] == [
        s.vertices for s in record.shapes
    ]
    reference = console._datastore.get_frames(record.reference.key)[0].data.astype(float)
    witness = console._datastore.get_frames(record.run.witness[0].key)[0].data.astype(float)
    assert witness[14:19, 46:51].mean() < 0.5 * reference[14:19, 46:51].mean()

    # A follow-up belongs to the record that ran, and the run left a fresh
    # draft current: select the finished record back before scanning it.
    dock._record_list.setCurrentRow(0)
    assert controller.current is record
    dock._comparison_button.click()
    _wait_run_terminal(qtbot, console)
    assert len(record.follow_ups) == 1 and record.follow_ups[0].key.startswith("single-haadf")
    # Nothing on screen was overwritten: the comparison split a tile of its own.
    assert len(console._workspace_tabs.current_workspace().panels()) == before + 1
    console.close()


def test_a_region_run_opens_no_contrast_window(qtbot, console: ConsoleWindow) -> None:
    """A region scan archives a frame of its own, so the run has two data keys.

    A multi-key result normally earns a second window for contrast. Not here:
    an engineering run's contrast is the reference, and it is already on
    screen in the window the shapes were drawn on.
    """
    from autoacem.qtui.engineering_geometry import Drag

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["region"].click()
    # 0.6 of a 20 nm frame: the sub-scan stays inside the column's field-of-view
    # range, which a smaller box would fall out of.
    controller.on_gesture(panel.image_panel, Drag(-0.3, -0.3, 0.3, 0.3, done=True))
    record = controller.current
    before = len(console._workspace_tabs.current_workspace().panels())

    dock._run_button.click()
    _wait_run_terminal(qtbot, console)
    assert record.state == "done" and record.run is not None
    assert len(record.run.data_keys) > 1  # the region frame and the witness
    panels = console._workspace_tabs.current_workspace().panels()
    assert len(panels) == before
    assert panel.shown_key == record.reference.key  # the reference was not buried
    console.close()


def test_a_region_drag_makes_a_region_and_its_grip_turns_it(qtbot, console: ConsoleWindow) -> None:
    """The box is dragged square with the frame and turned afterwards, once."""
    import math

    import pyqtgraph as pg

    from autoacem.qtui.engineering_geometry import Drag, RotateDrag, Undo

    panel = _bind_first_window(console, qtbot)
    canvas = panel.image_panel
    dock = console._engineering_panel
    controller = console._engineering
    store = type(console._session.engineering)

    dock._tools["region"].click()
    assert canvas.tool == "region"
    controller.on_gesture(canvas, Drag(-0.3, -0.3, 0.3, 0.3, done=False))
    assert controller.current.shapes == []  # a drag in progress is not a shape yet
    controller.on_gesture(canvas, Drag(-0.3, -0.3, 0.3, 0.3, done=True))
    record = controller.current
    shape = record.shapes[0]
    assert shape.kind == "region" and shape.angle_rad == 0.0
    assert canvas._rotate_handle is not None and canvas._rotate_handle[0] == shape.shape_id

    # Mid-drag the box turns on screen but nothing is written to the store.
    controller.on_gesture(canvas, RotateDrag(shape.shape_id, math.pi / 4, done=False))
    assert record.shape(shape.shape_id).angle_rad == pytest.approx(math.pi / 4)
    reloaded = store(console._session.engineering.folder).get(record.record_id)
    assert reloaded.shapes[0].angle_rad == 0.0

    controller.on_gesture(canvas, RotateDrag(shape.shape_id, math.pi / 3, done=True))
    assert record.shape(shape.shape_id).angle_rad == pytest.approx(math.pi / 3)
    reloaded = store(console._session.engineering.folder).get(record.record_id)
    assert reloaded.shapes[0].angle_rad == pytest.approx(math.pi / 3)
    assert dock._angle_spin.value() == pytest.approx(60.0, abs=0.1)
    labels = [i for i in canvas._overlay_extras if isinstance(i, pg.TextItem)]
    assert labels and labels[0].toPlainText().endswith(" px · parks")

    # A rotation is one edit, not one per mouse move: undo unturns the box.
    controller.on_gesture(canvas, Undo())
    assert record.shape(shape.shape_id).angle_rad == 0.0
    labels = [i for i in canvas._overlay_extras if isinstance(i, pg.TextItem)]
    assert labels and labels[0].toPlainText().endswith(" px · hardware scan")
    console.close()


def test_a_run_refused_mid_pattern_marks_the_record_failed(qtbot, console: ConsoleWindow) -> None:
    """Every ending is recorded, not only the happy one — and drawing comes back."""
    from autoacem.qtui.engineering_geometry import Click

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))
    dock._dwell_spin.setValue(200_000.0)
    dock._budget_spin.setValue(0.1)  # less beam time than the shape asks for
    record = controller.current
    assert record.max_exposure_s == pytest.approx(0.1)

    dock._run_button.click()
    _wait_run_terminal(qtbot, console)
    assert record.state == "failed"
    assert record.run is not None and record.run.error
    assert record.run.witness == [] and record.run.stops == 0
    assert dock._tools["points"].isEnabled()  # the record is editable again
    assert console._lamp.objectName() == "lampFault"
    console.close()


def test_records_survive_a_console_rebuild_on_the_same_session(qtbot, tmp_path: Path) -> None:
    from autoacem.qtui.engineering_geometry import Click

    config = SiteConfig(
        name="qtui-twin",
        backend=TwinBackendConfig(seed=3, particle_count=60),
        data=DataConfig(root=tmp_path / "outputs"),
    )
    first = ConsoleWindow(config)
    qtbot.addWidget(first)
    panel = _bind_first_window(first, qtbot)
    first._engineering_panel._tools["points"].click()
    first._engineering.on_gesture(panel.image_panel, Click(0.0, 0.0))
    record_id = first._engineering.current.record_id
    key = panel.shown_key
    first.close()

    second = ConsoleWindow(config)
    qtbot.addWidget(second)
    records = second._session.engineering.list()
    assert [r.record_id for r in records] == [record_id]
    assert second._engineering_panel._record_list.count() == 1
    shown = [
        p
        for _name, workspace in second._workspace_tabs.workspaces()
        for p in workspace.panels()
        if p.shown_key == key
    ]
    assert shown and shown[0].image_panel.overlay_shapes == tuple(records[0].shapes)
    # Nothing is bound yet in this console: the frame wears the record it
    # carries, not an editable one.
    assert shown[0].image_panel._overlay_style == "plain"
    second._engineering_panel._record_list.setCurrentRow(0)
    second._engineering_panel._open_reference_button.click()
    assert second._engineering.bound_ref.key == key
    second.close()


def test_closing_the_bound_window_unbinds_and_keeps_the_record(
    qtbot, console: ConsoleWindow
) -> None:
    """The binding dies with the tile; the record does not."""
    from autoacem.qtui.engineering_geometry import Click

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))
    record_id = controller.current.record_id

    console._workspace_tabs.current_workspace().close_panel(panel)
    assert controller.bound_panel is None and controller.bound_ref is None
    assert "not bound" in dock._binding.text()
    assert console._session.engineering.get(record_id) is not None
    assert dock._record_list.count() == 1

    # Nothing that follows may reach for the window that has gone.
    dock._record_list.setCurrentRow(0)
    console._start_run("single_haadf", {"size_px": 32, "dwell_time_s": 2e-7})
    _wait_run_terminal(qtbot, console)
    assert console._run_panel._status.text() == "Finished"
    console.close()


def test_running_drops_a_path_still_taking_clicks_from_the_params_too(
    qtbot, console: ConsoleWindow
) -> None:
    """A one-vertex path is dropped before the run is composed, not after."""
    from autoacem.qtui.engineering_geometry import Click

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))
    dock._tools["path"].click()
    controller.on_gesture(panel.image_panel, Click(-0.4, 0.4))
    record = controller.current
    assert len(record.shapes) == 2  # the points shape, and a path still open

    launched: list[tuple[str, dict]] = []
    console._start_run = lambda recipe, params: launched.append((recipe, params))
    dock._run_button.click()

    assert len(record.shapes) == 1 and record.shapes[0].kind == "points"
    assert len(launched) == 1
    recipe, params = launched[0]
    assert recipe == "beam_pattern"
    assert [shape["kind"] for shape in params["shapes"]] == ["points"]
    assert record.state == "draft"  # the run never started; the record says so
    console.close()


def test_deleting_the_current_record_empties_the_undo_stack(
    qtbot, console: ConsoleWindow
) -> None:
    from autoacem.qtui.engineering_geometry import Click, Undo

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))
    controller.on_gesture(panel.image_panel, Click(0.1, 0.1))  # the undo stack now holds shapes
    record_id = controller.current.record_id
    assert dock._record_list.currentRow() == 0

    dock._delete_record_button.click()
    assert console._session.engineering.get(record_id) is None
    fresh = controller.current
    assert fresh is not None and fresh.record_id != record_id and fresh.shapes == []

    controller.on_gesture(panel.image_panel, Undo())
    assert controller.current.shapes == []  # not the deleted record's shapes
    assert console._session.engineering.list() == []
    console.close()


def test_binding_refuses_a_frame_with_no_field_of_view(qtbot, console: ConsoleWindow) -> None:
    metadata = _metadata().model_copy(
        update={"scan_rotation_rad": 0.0, "field_of_view_m": 0.0}
    )
    panel = console._workspace_tabs.current_workspace().selected_panel()
    panel.show_key_frames("scaleless", [Frame(data=_frame_data(), metadata=metadata)])
    panel._engineer_button.click()
    assert console._engineering.bound_ref is None
    assert "field of view" in console.statusBar().currentMessage()
    console.close()


def test_run_dock_still_launches_beam_pattern_with_shapes(qtbot, console: ConsoleWindow) -> None:
    console._microscope.set_defocus(0.0)
    assert console._run_panel.select_recipe("beam_pattern")
    console._run_panel.set_params(
        {
            "field_of_view_m": 2e-8,
            "size_px": 64,
            "shapes": [{"kind": "points", "vertices": [[0.25, -0.25]], "dwell_s": 0.2}],
        }
    )
    params = console._run_panel.current_params()
    console._start_run("beam_pattern", params)
    _wait_run_terminal(qtbot, console)
    assert console._run_panel._status.text() == "Finished"
    assert console._microscope.dose_ledger()["points"] == 1
    console.close()


def test_undo_after_a_vertex_drag_restores_where_the_vertex_started(
    qtbot, console: ConsoleWindow
) -> None:
    """A drag is one edit, not one per mouse move: undo goes back before it."""
    from autoacem.qtui.engineering_geometry import Click, Undo, VertexDrag

    panel = _bind_first_window(console, qtbot)
    canvas = panel.image_panel
    controller = console._engineering
    console._engineering_panel._tools["points"].click()
    controller.on_gesture(canvas, Click(0.0, 0.0))
    shape_id = controller.current.shapes[0].shape_id

    controller.on_gesture(canvas, VertexDrag(shape_id, 0, 0.1, 0.1, done=False))
    controller.on_gesture(canvas, VertexDrag(shape_id, 0, 0.2, 0.2, done=False))
    controller.on_gesture(canvas, VertexDrag(shape_id, 0, 0.3, 0.3, done=True))
    assert controller.current.shape(shape_id).vertices == ((0.3, 0.3),)

    controller.on_gesture(canvas, Undo())
    assert controller.current.shape(shape_id).vertices == ((0.0, 0.0),)
    console.close()


def test_a_finished_record_locks_and_leaves_a_fresh_draft(qtbot, console: ConsoleWindow) -> None:
    """A run turns the record into evidence: it stops taking edits, and its
    shapes are cloned into a new draft that takes the operator's next move."""
    from autoacem.qtui.engineering_geometry import Click

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))
    dock._dwell_spin.setValue(200_000.0)
    dock._budget_spin.setValue(5.0)
    finished = controller.current

    dock._run_button.click()
    _wait_run_terminal(qtbot, console)
    assert finished.state == "done"

    draft = controller.current
    assert draft is not finished and draft.state == "draft" and draft.run is None
    assert [(s.kind, s.vertices, s.dwell_s) for s in draft.shapes] == [
        (s.kind, s.vertices, s.dwell_s) for s in finished.shapes
    ]
    assert {s.shape_id for s in draft.shapes}.isdisjoint({s.shape_id for s in finished.shapes})
    assert draft.reference == finished.reference
    assert (draft.cycles, draft.max_exposure_s, draft.blank_between) == (
        finished.cycles,
        finished.max_exposure_s,
        finished.blank_between,
    )
    assert console._session.engineering.get(draft.record_id) is not None  # listed at once
    assert dock._record_list.count() == 2

    # Selecting the finished record shows it locked: no tool, no editor, no Run.
    dock._record_list.setCurrentRow(0)
    assert controller.current is finished
    # And drawn as evidence rather than as ink: the read-only overlay, on the
    # very frame the dock is bound to, so the viewport refuses what the dock
    # refuses. The draft that succeeded it is editable again.
    assert panel.image_panel.overlay_shapes == tuple(finished.shapes)
    assert panel.image_panel._overlay_style == "plain"
    assert not dock._tools["points"].isEnabled()
    assert not dock._run_button.isEnabled() and not dock._label_edit.isEnabled()
    assert not dock._dwell_spin.isEnabled()
    assert dock._comparison_button.isEnabled()  # a follow-up frame is still allowed

    panel.image_panel.set_tool("points")  # a viewport still armed must not write
    controller.on_gesture(panel.image_panel, Click(-0.4, -0.4))
    controller._edit_shape(finished.shapes[0].shape_id, {"dwell_s": 0.4})
    controller._edit_record({"cycles": 7})
    assert len(finished.shapes) == 1 and finished.shapes[0].dwell_s == pytest.approx(0.2)
    assert finished.cycles == 1
    reloaded = type(console._session.engineering)(console._session.engineering.folder)
    stored = reloaded.get(finished.record_id)
    assert len(stored.shapes) == 1 and stored.shapes[0].dwell_s == pytest.approx(0.2)

    controller._run()
    assert "already run" in console.statusBar().currentMessage()
    assert console._active_run_id is None

    dock._record_list.setCurrentRow(1)
    assert controller.current is draft
    assert panel.image_panel._overlay_style == "editable"
    assert dock._tools["points"].isEnabled() and dock._label_edit.isEnabled()
    assert dock._run_button.isEnabled()
    console.close()


def test_the_armed_tool_follows_the_binding_and_a_run_disarms_both(
    qtbot, console: ConsoleWindow
) -> None:
    """One window draws at a time: the dock's tool arms whichever holds the binding."""
    panel = _bind_first_window(console, qtbot)
    dock = console._engineering_panel
    controller = console._engineering
    dock._tools["points"].click()
    assert panel.image_panel.tool == "points"

    workspace = console._workspace_tabs.current_workspace()
    other = workspace.split_panel(panel, Qt.Orientation.Horizontal)
    key = panel.shown_key
    other.show_key_frames(key, console._datastore.get_frames(key))
    other._engineer_button.click()
    assert controller.bound_panel is other
    assert panel.image_panel.tool is None  # the window that lost the binding disarms
    assert other.image_panel.tool == "points"  # and the one that took it arms

    controller.set_drawing_enabled(False)  # the column is busy
    assert other.image_panel.tool is None and dock.tool is None

    # The run took the tool away; the operator did not put it down, so it
    # comes back with the beam — on the window that still holds the binding.
    controller.set_drawing_enabled(True)
    assert dock.tool == "points" and other.image_panel.tool == "points"
    assert panel.image_panel.tool is None
    console.close()


def test_an_invalid_shape_edit_leaves_the_shape_alone_and_says_so(
    qtbot, console: ConsoleWindow
) -> None:
    from autoacem.qtui.engineering_geometry import Click

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    console._engineering_panel._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))
    shape = controller.current.shapes[0]

    controller._edit_shape(shape.shape_id, {"dwell_s": -1.0})
    assert controller.current.shape(shape.shape_id).dwell_s == pytest.approx(shape.dwell_s)
    assert "dwell_s" in console.statusBar().currentMessage()
    controller._edit_record({"cycles": 0})
    assert controller.current.cycles == 1
    assert "cycles" in console.statusBar().currentMessage()
    console.close()


# ------------------------------------------------------------ toolpath preview


def _draw_region_and_path(console: ConsoleWindow, qtbot):
    """Bind a window and draw one axis-aligned region and one path on it."""
    from autoacem.qtui.engineering_geometry import Click, Drag, Finish

    panel = _bind_first_window(console, qtbot)
    canvas = panel.image_panel
    dock = console._engineering_panel
    controller = console._engineering
    dock._tools["region"].click()
    controller.on_gesture(canvas, Drag(-0.3, -0.3, -0.1, -0.1, done=True))
    dock._tools["path"].click()
    controller.on_gesture(canvas, Click(0.1, 0.2))
    controller.on_gesture(canvas, Click(0.3, 0.2))
    controller.on_gesture(canvas, Finish())
    return panel, canvas, dock, controller


def test_the_toolpath_box_prices_the_programme_and_draws_its_walk(
    qtbot, console: ConsoleWindow, monkeypatch
) -> None:
    """The dock says what the run costs; the window shows where the beam goes."""
    from autoacem.instrument.types import TimingOverheads

    _panel, canvas, dock, controller = _draw_region_and_path(console, qtbot)
    programme = controller.programme
    assert programme is not None
    assert controller.programme is programme  # compiled once, held until an edit
    estimate = programme.estimate
    # 20 x 20 scanned pixels for the box, 21 parks along the 0.2-frame path.
    assert (estimate.pixels_scanned, estimate.stops) == (400, 21)

    assert dock._pass_label.text() == "pass 1/1 · region 1"
    assert dock._estimate_values["stops"].text() == "21"
    assert dock._estimate_values["pixels scanned"].text() == "400"
    assert dock._estimate_values["beam time"].text() == "21.1 s"
    # On the twin a stop costs its beam time and nothing else.
    assert estimate.wall_s_twin == pytest.approx(estimate.beam_s)
    assert dock._estimate_values["wall time · twin"].text() == "21.1 s"
    assert dock._warn_label.isHidden() and dock._warn_label.text() == ""

    # The walk is drawn on the bound window, in its pixels, marker parked.
    assert len(canvas._toolpath_points) == 421
    assert canvas._toolpath.isVisible() and canvas._toolpath_marker_index is None
    assert all(0.0 <= x <= 64.0 and 0.0 <= y <= 64.0 for x, y in canvas._toolpath_points)

    # A column charges for every park and every scan set-up; the dock spends
    # the backend's own measured numbers, not a constant in the console.
    monkeypatch.setattr(console, "timing_overheads", lambda: TimingOverheads(2e-3, 0.3))
    controller.refresh_preview()
    priced = controller.programme.estimate
    scans = sum(1 for one in controller.programme.passes if one.mode == "scan")
    assert priced.beam_s == pytest.approx(estimate.beam_s)
    assert priced.wall_s_column == pytest.approx(estimate.beam_s + 21 * 2e-3 + scans * 0.3)
    assert dock._estimate_values["wall time · column"].text() == "21.4 s"
    console.close()


def test_the_toolpath_animation_walks_the_programme_and_an_edit_stops_it(
    qtbot, console: ConsoleWindow
) -> None:
    _panel, canvas, dock, controller = _draw_region_and_path(console, qtbot)
    dock._speed_combo.setCurrentText("100×")
    dock._play_button.click()
    assert dock._play_button.isChecked() and dock._play_button.text() == "Pause"

    qtbot.wait(300)
    assert canvas._toolpath_marker_index > 0
    assert dock._pass_label.text().startswith("pass 1/1 · ")

    # Any edit takes the marker off the frame: the programme under it changed.
    dock._dwell_spin.setValue(100.0)
    assert controller.current.shapes[1].dwell_s == pytest.approx(1e-4)
    assert canvas._toolpath_marker_index is None
    assert not dock._play_button.isChecked() and dock._play_button.text() == "Play"
    assert not controller._timer.isActive()
    console.close()


def test_instant_speed_puts_the_marker_on_the_last_stop(qtbot, console: ConsoleWindow) -> None:
    _panel, canvas, dock, controller = _draw_region_and_path(console, qtbot)
    dock._speed_combo.setCurrentText("instant")
    dock._play_button.click()
    assert canvas._toolpath_marker_index == len(canvas._toolpath_points) - 1
    assert dock._pass_label.text() == "pass 1/1 · path 2"  # the last pass of the walk
    # Instant is over before the first frame is painted: nothing is playing.
    assert not dock._play_button.isChecked() and not controller._timer.isActive()
    console.close()


def test_the_toolpath_warns_on_the_parked_seconds_the_ledger_meters(
    qtbot, console: ConsoleWindow
) -> None:
    """The budget line is the driver's refusal, in the driver's own units.

    The exposure ledger meters what the *driver* spends: an axis-aligned
    region is spent by the scan generator and costs the budget nothing
    (``BeamPattern.exposure_budget_s``). Advice, not a veto — the Run button
    stays live either way.
    """
    _panel, _canvas, dock, controller = _draw_region_and_path(console, qtbot)
    dock._budget_spin.setValue(1.0)
    # 21 parks of 50 ms is 1.05 s of parked beam against a 1 s budget.
    assert "parked beam time 1.05 s exceeds the budget 1 s" in dock._warn_label.text()
    # The ledger trips on the park that would overrun, mid-run: what is
    # already exposed stays exposed and is witnessed. "Refuse" would promise
    # a run that never started.
    assert "the run will stop at the budget" in dock._warn_label.text()
    assert not dock._warn_label.isHidden()
    assert dock._run_button.isEnabled()

    # Drop the path: what is left is 20 s of scanned beam time against the
    # same 1 s budget — and no refusal, because the driver parks for none of
    # it. The estimate table still says what the whole run costs.
    controller._delete_selected()
    assert [s.kind for s in controller.current.shapes] == ["region"]
    assert controller.programme.estimate.beam_s == pytest.approx(20.0)
    assert controller.current.worst_case_exposure_s() == 0.0
    assert dock._estimate_values["beam time"].text() == "20 s"
    assert dock._warn_label.text() == "" and dock._warn_label.isHidden()

    dock._budget_spin.setValue(100.0)
    assert dock._warn_label.text() == "" and dock._warn_label.isHidden()
    console.close()


def test_closing_the_console_stops_the_preview_timer(qtbot, console: ConsoleWindow) -> None:
    """A Qt timer outlives the widgets it drives; this one must not."""
    _panel, _canvas, dock, controller = _draw_region_and_path(console, qtbot)
    dock._play_button.click()
    assert controller._timer.isActive()
    console.close()
    assert controller._timer.isActive() is False
    controller._tick()  # a stray tick after the console is gone must not raise
    assert controller._timer.isActive() is False


def test_the_toolpath_names_a_stop_off_the_frame_and_a_shape_that_cannot_run() -> None:
    """The two refusals the driver would make, said before the beam is unblanked.

    No gesture can draw a park off the frame — every vertex is a fraction in
    -0.5..0.5, and the compiled walk stays inside the circle through the
    frame's corners — so the reach check is put to a programme built by hand,
    the way one could arrive from an edited record file.
    """
    from autoacem.engineering import (
        EngineeringRecord,
        Estimate,
        Pass,
        Programme,
        Shape,
        compile_programme,
    )
    from autoacem.observation.records import FrameRef
    from autoacem.plans.patterns import FrameGeometry
    from autoacem.qtui.engineering_controller import _toolpath_warnings

    record = EngineeringRecord(
        reference=FrameRef(key="k", index=0, archival=True, shape=(64, 64), dtype="uint16"),
        field_of_view_m=2e-8,
        shapes=[
            Shape(kind="points", vertices=((0.0, 0.0),), dwell_s=0.01),
            Shape(kind="region", vertices=((0.1, 0.1), (0.1, 0.1))),  # no area
        ],
    )
    frame = FrameGeometry(field_of_view_m=record.field_of_view_m)
    compiled = compile_programme(record.shapes, frame, schedule=record.schedule)
    assert [one.shape_id for one in compiled.passes] == [record.shapes[0].shape_id]
    warnings = _toolpath_warnings(record, compiled)
    assert len(warnings) == 1
    assert warnings[0].startswith("shape 2 cannot run: region has no area")

    # A dwell the scan generator will not take is the same kind of refusal,
    # said in the same words the recipe refuses the run with — the dock used
    # to say nothing at all, because the compiler accepted what the column
    # would not (``ShapeParams.scan_settings``).
    slow = record.model_copy(
        update={
            "shapes": [
                Shape(kind="region", vertices=((-0.1, -0.1), (0.1, 0.1)), dwell_s=2.0),
            ]
        }
    )
    compiled = compile_programme(slow.shapes, frame, schedule=slow.schedule)
    assert compiled.passes == ()
    assert _toolpath_warnings(slow, compiled) == [
        "shape 1 cannot run: pixel dwell 2 s exceeds the scan limit 1 s"
    ]

    fov = record.field_of_view_m
    off_frame = Programme(
        passes=(
            Pass(
                shape_id=record.shapes[0].shape_id,
                kind="points",
                mode="parks",
                index=1,
                total=1,
                stops=((0.0, 0.0, 0.01), (fov, 0.0, 0.01)),
                dwell_s=0.01,
            ),
        ),
        estimate=Estimate(
            stops=2, pixels_scanned=0, beam_s=0.02, wall_s_twin=0.02, wall_s_column=0.02
        ),
        field_of_view_m=fov,
    )
    assert _toolpath_warnings(record, off_frame)[0] == "stop 2 is off the reference frame"


def test_a_finished_run_hands_the_tool_back_and_its_draft_keeps_the_schedule(
    qtbot, console: ConsoleWindow
) -> None:
    """The run borrows the drawing tool; when it ends, the operator has it again.

    The console releases drawing *before* the record takes its outcome, so at
    the moment the lock lifts the record is still "running" and still refuses
    edits. The tool must not be dropped there, which would leave the dock and
    the viewport disarmed after every run. It is handed back once the
    successor draft exists, and that draft inherits the schedule the operator
    chose, not the default.
    """
    from autoacem.qtui.engineering_geometry import Click

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))
    dock._schedule_combo.setCurrentText("interleaved")
    dock._dwell_spin.setValue(1000.0)  # 1 ms — a short exposure
    ran = controller.current
    assert panel.image_panel.tool == "points"

    dock._run_button.click()
    assert dock.tool is None and panel.image_panel.tool is None  # the column has it

    _wait_run_terminal(qtbot, console)
    assert ran.state == "done"
    assert dock.tool == "points"
    assert panel.image_panel.tool == "points"
    draft = controller.current
    assert draft is not ran and draft.state == "draft"
    assert draft.schedule == "interleaved"
    console.close()


def test_the_dock_warns_when_a_park_is_shorter_than_the_columns_own_overhead(
    qtbot, console: ConsoleWindow, monkeypatch
) -> None:
    """A 4 µs park on a column whose deflector write costs 2 ms is a 2 ms exposure.

    A region turned a few degrees becomes thousands of parks; priced at their
    dwell they read as microseconds of dose, while the probe actually rests
    for the write's own round trip. The column row says what would really be
    deposited, and the warning says why the two numbers differ.
    """
    from autoacem.instrument.types import TimingOverheads
    from autoacem.qtui.engineering_geometry import Drag
    from autoacem.qtui.panels.engineering_panel import _seconds

    panel = _bind_first_window(console, qtbot)
    canvas = panel.image_panel
    controller = console._engineering
    dock = console._engineering_panel
    dock._tools["region"].click()
    controller.on_gesture(canvas, Drag(-0.25, -0.25, 0.25, 0.25, done=True))
    dock._angle_spin.setValue(17.0)  # turned: the driver parks over it
    dock._pitch_spin.setValue(0.5)  # nm
    dock._dwell_spin.setValue(4.0)  # µs

    programme = controller.programme
    stops = programme.estimate.stops
    assert stops > 100 and programme.passes[0].mode == "parks"
    # On the twin nothing is charged per park, so nothing is said.
    assert programme.estimate.parked_beam_s_column == pytest.approx(stops * 4e-6)
    assert dock._warn_label.text() == ""

    monkeypatch.setattr(console, "timing_overheads", lambda: TimingOverheads(2e-3, 0.3))
    controller.refresh_preview()
    priced = controller.programme.estimate
    assert priced.beam_s == pytest.approx(stops * 4e-6)
    assert priced.parked_beam_s_column == pytest.approx(stops * 2e-3)
    assert dock._estimate_values["parked beam · column"].text() == _seconds(stops * 2e-3)
    assert (
        f"{stops} parks below the column's 0.002 s overhead — "
        "dose per stop is the overhead, not the dwell"
    ) in dock._warn_label.text()
    console.close()


def test_pricing_a_hundred_thousand_stop_record_is_one_pass_over_the_stops() -> None:
    """An edit prices the whole run without re-walking every pass's stops.

    A rotated region's stops are one tuple shared by every pass of the shape,
    and the cycles repeat those passes: walking them per pass, per cycle, in
    the estimate, again in the reach check and again in the dock's own second
    compile cost about four seconds per keystroke near the console's cap.
    Everything below reads numbers the compiler worked out once.
    """
    import time

    from autoacem.engineering import EngineeringRecord, Shape, compile_programme, readout
    from autoacem.observation.records import FrameRef
    from autoacem.plans.patterns import FrameGeometry
    from autoacem.qtui.engineering_controller import _toolpath_warnings

    record = EngineeringRecord(
        reference=FrameRef(key="k", index=0, archival=True, shape=(64, 64), dtype="uint16"),
        field_of_view_m=2e-8,
        cycles=5,
        shapes=[
            Shape(
                kind="region",
                vertices=((-0.25, -0.25), (0.25, 0.25)),
                angle_rad=0.3,
                pitch_m=3.16e-11,
                dwell_s=4e-6,
                passes=20,
            )
        ],
    )
    frame = FrameGeometry(field_of_view_m=record.field_of_view_m)
    started = time.perf_counter()
    programme = compile_programme(
        record.shapes, frame, schedule=record.schedule, cycles=record.cycles
    )
    out = readout(record, programme=programme)  # what the dock shows, not a second compile
    warnings = _toolpath_warnings(record, programme)
    elapsed = time.perf_counter() - started

    assert len(programme.passes) == 100
    assert len(programme.passes[0].stops) > 100_000
    assert out.estimate.stops == programme.estimate.stops == 100 * len(programme.passes[0].stops)
    assert warnings == []
    assert elapsed < 0.5


def test_a_store_that_cannot_write_does_not_break_the_run(
    qtbot, console: ConsoleWindow
) -> None:
    """A full disk is a status message, not a traceback out of the Run button."""
    from autoacem.qtui.engineering_geometry import Click

    panel = _bind_first_window(console, qtbot)
    controller = console._engineering
    console._engineering_panel._tools["points"].click()
    controller.on_gesture(panel.image_panel, Click(0.25, -0.25))

    def boom(record) -> None:
        raise OSError("no space left on device")

    controller.store.save = boom
    launched: list[tuple[str, dict]] = []
    console._start_run = lambda recipe, params: launched.append((recipe, params))
    console._engineering_panel._run_button.click()
    assert launched  # the run was still composed and handed over
    assert "could not save" in console.statusBar().currentMessage()
    console.close()


def test_a_run_that_finished_with_warnings_says_so_in_amber(qtbot) -> None:
    """The idpc workflow's low-signal note must not hide among the result rows."""
    from autoacem.qtui.panels.run_panel import RunPanel
    from autoacem.recipes import RECIPES
    from autoacem.recipes.engine import RecipeResult

    panel = RunPanel(RECIPES)
    qtbot.addWidget(panel)
    now = utc_now()

    def result(summary: dict) -> RecipeResult:
        return RecipeResult(
            recipe="idpc",
            started_at=now,
            finished_at=now,
            succeeded=True,
            data_keys=[],
            summary=summary,
        )

    panel.show_finished(result({"warnings": []}))
    assert panel._status.text() == "Finished" and panel._status_role == "finished"
    panel.show_finished(result({"warnings": ["Low signal: 0.4 dark-frame spreads."]}))
    assert panel._status.text() == "Finished with 1 warning — see Warnings"
    assert panel._status_role == "stopped"
    assert ("Warnings", "Low signal: 0.4 dark-frame spreads.") in panel.summary_rows()
