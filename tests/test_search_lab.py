"""The twin search lab: park, run, watch, compare.

Offscreen and twin-only like the rest of the suite. The lab spawns worker
threads, so every test here waits for them to land and destroys the window
eagerly — a QThread still running at teardown can segfault the process.
"""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QCheckBox

from autoacem.analysis import (
    BoundaryCorner,
    BoundaryGraph,
    BoundaryProbeRanking,
    BoundaryTooth,
    CarrierBoundaryModel,
    CarrierFrame,
    EdgeAnchor,
    FlankLine,
    FrameClass,
    FrameObservation,
    ToothObservation,
)
from autoacem.analysis.search import PATTERN_NAMES
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition, utc_now
from autoacem.plans import Acquire, Compute, Mark, StashFrame
from autoacem.qtui.search_lab import SearchLabWindow, _RecipeAnalysisGeneration, _TraceStepEvents
from autoacem.recipes import FindCarrierTeeth, InspectFlanks, MapCarrierEdge, TraceCarrierBoundary
from autoacem.recipes.engine import RecipeResult
from autoacem.sim.edge_search import RungRun, SearchCancelled, SweepRow, TrialOutcome
from autoacem.survey_contract import CircleXY, SurveyBudgetPolicy, SurveyContract

_UM = 1e-6


def _lab_twin_config(**updates: object) -> TwinBackendConfig:
    values: dict[str, object] = {
        "sample": "half_grid",
        "seed": 5,
        "lamella_count": 2,
        "carrier": "measured-10gm04",
        "carrier_response": "measured",
        "time_scale": 0.0,
    }
    values.update(updates)
    return TwinBackendConfig(**values)


@pytest.fixture()
def lab(qtbot):
    window = SearchLabWindow(
        survey_contract=SurveyContract.for_testing(), twin_config=_lab_twin_config()
    )
    qtbot.addWidget(window)
    window._delay_spin.setValue(0)  # no animation pause: tests are not a demo
    yield window
    for worker in (window._worker, window._sweeper):
        if worker is not None:
            worker.cancel()
            worker.wait(5000)
    window.close()
    window.deleteLater()


def _run_and_wait(qtbot, lab) -> None:
    lab._on_run()
    qtbot.waitUntil(lambda: lab._worker is None, timeout=60000)


def test_legend_does_not_force_the_window_wider_than_its_initial_size(lab) -> None:
    """A one-line semantic legend must not impose a multi-monitor minimum width."""
    assert lab.minimumSizeHint().width() <= lab.width()


def test_visible_legends_are_concise_non_wrapping_keys(lab) -> None:
    """Long explanatory legend prose belongs in a tooltip, not the plot width."""
    assert len(lab._legend_labels) == 2
    assert all(not label.wordWrap() for label in lab._legend_labels)
    assert all(len(label.text()) < 430 for label in lab._legend_labels)
    assert "vacuum" in lab._legend_tooltip()
    assert "inference input" in lab._legend_tooltip()


def _pick_carrier(lab, name: str) -> None:
    """Select a world by its grid_profile name, not its display text."""
    index = lab._carrier_combo.findData(name)
    assert index >= 0, f"no {name!r} entry in the carrier combo"
    lab._carrier_combo.setCurrentIndex(index)


def _select_r2_strategy(lab, strategy: str) -> None:
    """Select an R2 policy by its stable value, never by display order."""
    index = lab._r2_strategy_combo.findData(strategy)
    assert index >= 0, f"no {strategy!r} R2 strategy"
    lab._r2_strategy_combo.setCurrentIndex(index)


def _show_completed_results(lab) -> None:
    """Put one completed run and comparison into the display under test."""
    lab._on_completed(
        TrialOutcome(
            pattern="ray_geometric",
            scenario=lab._scenario(*lab._park_um),
            edge_found=True,
            straddles_truth=True,
            frames=3,
            travel_m=20 * _UM,
            anchor_x_m=10 * _UM,
            anchor_y_m=20 * _UM,
            flat_edge_error_m=0.0,
        )
    )
    lab._on_sweep_done(
        {
            "ray_geometric": SweepRow(
                pattern="ray_geometric",
                trials=1,
                hits=1,
                frames=[3],
                travel_m=[20 * _UM],
                tooth_runs=1,
            )
        }
    )
    assert lab._report.toPlainText()
    assert lab._table.rowCount() == 1


def _rotated_13_degree_lab(qtbot) -> SearchLabWindow:
    """The documented measured-grid world with room for either R2 outcome."""
    window = SearchLabWindow(
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        twin_config=_lab_twin_config(
            seed=42,
            lamella_count=2,
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=math.radians(13.0),
            stage_travel_m=2e-3,
        ),
    )
    qtbot.addWidget(window)
    window._delay_spin.setValue(0)
    window._rung_combo.setCurrentIndex(1)
    window._rays_spin.setValue(4)
    window._step_spin.setValue(120.0)
    window._frames_spin.setValue(400)
    window._sweep_step_spin.setValue(50.0)
    window._sweep_span_spin.setValue(850.0)
    return window


def _assert_rotated_terminal_evidence(window: SearchLabWindow) -> None:
    field = window._evidence_field
    flood = window._flood_posterior
    assert window._evidence_frames
    assert field is not None
    assert field.resolved
    assert field.coverage.sum() > 0
    assert field.input_count + len(field.exclusions) == len(window._evidence_frames)
    assert flood is not None
    assert flood.resolved
    assert np.all(flood.flood_support[flood.domain_mask] > 0.0)
    assert flood.input_count == len(window._evidence_frames)
    assert all(frame.metadata.scan_rotation_rad == 0.0 for frame in window._evidence_frames)
    terminal_report = window._report.toPlainText()
    for view_name in (
        "Observed metal probability",
        "Observed boundary support",
        "Flood metal posterior",
        "Flood sampling confidence",
    ):
        assert window._view_combo.findText(view_name) >= 0
        window._view_combo.setCurrentText(view_name)
        assert window._evidence_item.isVisible()
        assert not window._image.isVisible()
        assert all(not item.isVisible() for item in window._frame_items)
        assert all(not item.isVisible() for item in window._post_items)
        assert window._report.toPlainText() == terminal_report


def _frame_at(x_m: float, y_m: float) -> Frame:
    """One already-acquired survey frame, for cancellation display tests."""
    return Frame(
        data=np.ones((16, 16), dtype=np.uint16),
        metadata=FrameMetadata(
            acquired_at=utc_now(),
            detector="DF-S",
            optical_mode=OpticalMode.STEM,
            field_of_view_m=22.4 * _UM,
            pixel_size_m=1.4 * _UM,
            defocus_m=0.0,
            dwell_time_s=1 * _UM,
            stage=StagePosition(x=x_m, y=y_m, alpha=0.0, beta=0.0),
            is_beam_blanked=False,
            scan_rotation_rad=0.0,
        ),
    )


def _edge_frame_at(
    x_m: float,
    y_m: float,
    *,
    pixel_size_m: float = 1.4 * _UM,
) -> Frame:
    """One dark-metal edge whose quiet majority lets empirical levels lock."""
    data = np.full((32, 32), 1000, dtype=np.uint16)
    data[:, -6:] = 100
    return Frame(
        data=data,
        metadata=FrameMetadata(
            acquired_at=utc_now(),
            detector="DF-S",
            optical_mode=OpticalMode.STEM,
            field_of_view_m=32 * pixel_size_m,
            pixel_size_m=pixel_size_m,
            defocus_m=0.0,
            dwell_time_s=1 * _UM,
            stage=StagePosition(x=x_m, y=y_m, alpha=0.0, beta=0.0),
            is_beam_blanked=False,
            scan_rotation_rad=0.0,
        ),
    )


def _displayed_rgba(lab) -> np.ndarray:
    """Return the evidence raster in the flood result's row/column basis."""
    return np.asarray(lab._evidence_item.image).transpose(1, 0, 2)


def _boundary_analysis_fingerprint(lab) -> tuple[object, ...]:
    """Canonical public values proving refresh/view/Park operations are read-only."""
    graph = lab._boundary_graph
    model = lab._boundary_model
    ranking = lab._boundary_probe_ranking
    assert isinstance(graph, BoundaryGraph)
    assert isinstance(model, CarrierBoundaryModel)
    assert isinstance(ranking, BoundaryProbeRanking)
    graph_fingerprint = (
        graph.input_digest,
        graph.config_digest,
        graph.threshold,
        graph.complete,
        graph.incomplete_reason,
        tuple(
            (
                vertex.position.x,
                vertex.position.y,
                vertex.position_sigma_m,
                vertex.kind,
                vertex.evidence_ids,
            )
            for vertex in graph.vertices
        ),
        tuple(
            (
                arc.vertex_ids,
                arc.status,
                arc.points_m.tobytes(),
                arc.tangents.tobytes(),
                arc.vacuum_to_metal_normals.tobytes(),
                arc.support.tobytes(),
                arc.direct_fraction.tobytes(),
            )
            for arc in graph.arcs
        ),
    )
    main = model.main_edge
    model_fingerprint = (
        model.analysis_digest,
        model.complete,
        model.ambiguous_arc_indices,
        None
        if main is None
        else (
            main.point_x_m,
            main.point_y_m,
            main.tangent_x,
            main.tangent_y,
            main.confirmed_length_m,
            main.arc_indices,
        ),
        tuple(
            (
                corner.position.x,
                corner.position.y,
                corner.arc_index,
                corner.point_index,
                corner.signed_turn_rad,
                corner.persistent_scales_m,
            )
            for corner in model.corners
        ),
        tuple(
            (
                tooth.departure_root.x,
                tooth.departure_root.y,
                tooth.return_root.x,
                tooth.return_root.y,
                tooth.tip_points_m.tobytes(),
                tooth.departure_flank_points_m.tobytes(),
                tooth.return_flank_points_m.tobytes(),
                tooth.width_m,
                tooth.height_m,
                tooth.confidence,
            )
            for tooth in model.teeth
        ),
    )
    ranking_fingerprint = (
        ranking.complete,
        ranking.incomplete_reason,
        ranking.unresolved_inradius_upper_bound_m,
        tuple(
            (
                probe.position.x,
                probe.position.y,
                probe.reason,
                probe.target_x_m,
                probe.target_y_m,
                probe.expected_information,
                probe.source_arc_index,
            )
            for probe in ranking.probes
        ),
    )
    return graph_fingerprint, model_fingerprint, ranking_fingerprint


def _boundary_arc_plot_items(lab, status: str) -> tuple[pg.PlotDataItem, ...]:
    """Normalize the allowed one-item or per-arc rendering representation."""
    value = lab._boundary_arc_items[status]
    if isinstance(value, pg.PlotDataItem):
        return (value,)
    return tuple(value)


def _finite_plot_polylines(items: tuple[pg.PlotDataItem, ...]) -> tuple[np.ndarray, ...]:
    """Return finite polylines, allowing a renderer to use NaN separators."""
    polylines: list[np.ndarray] = []
    for item in items:
        x_values, y_values = item.getData()
        if x_values is None or y_values is None:
            continue
        points = np.column_stack(
            (
                np.asarray(x_values, dtype=np.float64),
                np.asarray(y_values, dtype=np.float64),
            )
        )
        finite = np.isfinite(points).all(axis=1)
        start = 0
        for stop in np.flatnonzero(~finite):
            if stop > start:
                polylines.append(points[start:stop])
            start = int(stop) + 1
        if start < len(points):
            polylines.append(points[start:])
    return tuple(polyline for polyline in polylines if len(polyline))


def _native_map_run(*, degrees: float = 30.0) -> tuple[RungRun, CarrierFrame, ToothObservation]:
    """Build one independently typed R2 result for display-boundary tests."""
    angle = math.radians(degrees)
    tangent_x, tangent_y = math.cos(angle), math.sin(angle)
    outward_x, outward_y = -tangent_y, tangent_x
    first = EdgeAnchor(
        position=StagePosition(x=0.0, y=0.0),
        inward_x=-outward_x,
        inward_y=-outward_y,
        position_sigma_m=10 * _UM,
        direction_sigma_rad=math.radians(1.0),
        direction_source="edge_frame",
        evidence_id="display:first",
    )
    second = first.model_copy(
        update={
            "position": StagePosition(x=400 * _UM * tangent_x, y=400 * _UM * tangent_y),
            "evidence_id": "display:second",
        }
    )
    frame = CarrierFrame.from_anchors(
        first,
        second,
        max_normal_disagreement_rad=math.radians(2.0),
        max_tangent_normal_error_rad=math.radians(2.0),
    )
    left = frame.stage_at(along_m=110 * _UM, outward_m=95 * _UM)
    right = frame.stage_at(along_m=190 * _UM, outward_m=95 * _UM)
    tooth = ToothObservation(
        center=frame.stage_at(along_m=150 * _UM, outward_m=95 * _UM),
        left_flank=FlankLine(point=left, direction_x=frame.outward_x, direction_y=frame.outward_y),
        right_flank=FlankLine(
            point=right, direction_x=frame.outward_x, direction_y=frame.outward_y
        ),
        width_m=80 * _UM,
        truncated=False,
        evidence_ids=("display:left", "display:right"),
    )
    run = RungRun(
        rung="map_carrier_edge",
        succeeded=True,
        summary={
            "carrier_frame": frame.model_dump(mode="json"),
            "tooth_observations": [tooth.model_dump(mode="json")],
            "posts_found": 1,
            "pitch_m": None,
            "swept_from_along_m": -300 * _UM,
            "swept_to_along_m": 300 * _UM,
            "span_clipped_by_contract": False,
        },
        stops=(),
        frames=12,
        travel_m=0.0,
    )
    return run, frame, tooth


def test_the_lab_opens_on_its_configured_grid(lab) -> None:
    """The configured real 10GM04 world retains its uneven measured geometry."""
    assert lab._carrier_name() == "measured-10gm04"
    assert len(lab._sample.post_shapes) == 4
    widths = sorted((box.aabb()[2] - box.aabb()[0]) for box in lab._sample.post_shapes)
    assert widths == pytest.approx([51 * _UM, 56 * _UM, 108 * _UM, 110 * _UM])
    xs = sorted(box.cx for box in lab._sample.post_shapes)
    assert xs == pytest.approx([-456 * _UM, -101 * _UM, 100 * _UM, 454 * _UM])
    # The end walls are on the map as named ground truth: they are metal the
    # classifier calls BULK, sitting just past the stage's travel, and no
    # recipe has a term for them — the operator has to see what the metal at
    # the map's edge actually is. (No sweep can reach one: they start at
    # |x| = 1075 um, beyond the 990 um envelope.)
    assert len(lab._sample.wall_shapes) == 2
    tags = [item.toPlainText() for item in lab._post_items if isinstance(item, pg.TextItem)]
    assert tags.count("end wall") == 2
    assert lab._image.image is not None


def test_lab_binds_the_configured_twin_world_to_underlay_and_run(qtbot) -> None:
    """Mount offsets and detector response stay attached to every Lab action."""
    twin_config = _lab_twin_config(
        seed=17,
        lamella_count=3,
        carrier="vendor",
        carrier_response="idealized",
        carrier_rotation_rad=math.radians(12.5),
        mount_offset_x_m=250e-6,
        mount_offset_y_m=-120e-6,
    )
    window = SearchLabWindow(survey_contract=SurveyContract.for_testing(), twin_config=twin_config)
    qtbot.addWidget(window)
    try:
        (x0, y0), (x1, y1) = window._sample.flat_edge_segment_m()
        run_config = window._run_spec(window._scenario(*window._park_um)).effective_twin_config()

        assert window._carrier_name() == "vendor"
        assert window._seed_spin.value() == 17
        assert window._lamella_spin.value() == 3
        assert window._rotation_spin.value() == pytest.approx(12.5)
        assert ((x0 + x1) / 2.0, (y0 + y1) / 2.0) == pytest.approx((250e-6, -120e-6))
        assert run_config.mount_offset_x_m == pytest.approx(250e-6)
        assert run_config.mount_offset_y_m == pytest.approx(-120e-6)
        assert run_config.carrier_response == "idealized"
        assert run_config.carrier_rotation_rad == pytest.approx(math.radians(12.5))
    finally:
        window.close()
        window.deleteLater()


def test_compare_passes_the_configured_twin_template(qtbot, monkeypatch) -> None:
    """Compare preserves the base world while sweep varies Scenario controls."""
    from autoacem.sim.edge_search import SweepRow

    twin_config = _lab_twin_config(
        mount_offset_x_m=250e-6,
        mount_offset_y_m=-120e-6,
        carrier_response="idealized",
    )
    window = SearchLabWindow(survey_contract=SurveyContract.for_testing(), twin_config=twin_config)
    qtbot.addWidget(window)
    captured: list[TwinBackendConfig] = []

    def fake_sweep(
        scenarios: list[object], patterns: list[str], **settings: object
    ) -> dict[str, SweepRow]:
        template = settings["twin_config_template"]
        assert isinstance(template, TwinBackendConfig)
        captured.append(template)
        return {
            pattern: SweepRow(pattern=pattern, trials=len(scenarios), hits=0)
            for pattern in patterns
        }

    monkeypatch.setattr("autoacem.qtui.search_lab.sweep", fake_sweep)
    try:
        window._trials_spin.setValue(1)
        window._on_compare()
        qtbot.waitUntil(lambda: window._sweeper is None, timeout=30000)

        assert captured == [twin_config]
        assert window._table.rowCount() == len(PATTERN_NAMES)
    finally:
        window.close()
        window.deleteLater()


def test_lab_rung_budgets_are_derived_from_the_survey_contract(qtbot) -> None:
    """Hidden parent budgets must not exceed the contract shown in the Lab."""
    contract = SurveyContract.for_testing().model_copy(
        update={"budget": SurveyBudgetPolicy(default_total_frames=80, maximum_total_frames=100)}
    )
    window = SearchLabWindow(survey_contract=contract, twin_config=_lab_twin_config())
    qtbot.addWidget(window)
    try:
        spec = window._run_spec(window._scenario(*window._park_um))

        assert window._frames_spin.maximum() == 100
        assert window._frames_spin.value() == 100
        assert spec.search_total_frames == 100
        assert spec.map_total_frames == 100
    finally:
        window.close()
        window.deleteLater()


def test_rung_two_effective_params_match_visible_scan_settings(lab) -> None:
    """The sparse baseline's retained R1 child inherits visible scan settings."""
    lab._detector_combo.setCurrentText("BF-S")
    lab._dwell_spin.setValue(20.0)
    lab._pattern_combo.setCurrentText("spiral")
    lab._rays_spin.setValue(7)
    lab._step_spin.setValue(75.0)

    params = lab._params_for_rung(1)

    assert isinstance(params, FindCarrierTeeth.Params)
    assert params.edge.detector == "BF-S"
    assert params.edge.dwell_time_s == pytest.approx(20e-6)
    assert params.edge.pattern == "spiral"
    assert params.edge.rays == 7
    assert params.edge.step_m == pytest.approx(75 * _UM)
    assert params.edge.size_px == lab._scenario(*lab._park_um).size_px


def test_rung_two_defaults_to_sparse_two_sentinel_with_explicit_dense_fallback(lab) -> None:
    """A missing or wrongly ordered selector must never make dense tracing the baseline."""
    lab._rung_combo.setCurrentIndex(1)

    assert lab._r2_strategy_combo.currentData() == "two_sentinel"
    assert isinstance(lab._params_for_rung(1), FindCarrierTeeth.Params)
    assert "sparse" in lab._carry_label.text()

    dense_index = lab._r2_strategy_combo.findData("dense_boundary_fallback")
    assert dense_index >= 0
    lab._r2_strategy_combo.setCurrentIndex(dense_index)

    assert isinstance(lab._params_for_rung(1), TraceCarrierBoundary.Params)
    assert "fallback" in lab._carry_label.text()


def test_rung_two_strategy_is_frozen_in_the_captured_action(lab) -> None:
    """Changing the editor after capture cannot switch the recipe owned by a worker."""
    lab._rung_combo.setCurrentIndex(1)
    action = lab._capture_action()

    lab._r2_strategy_combo.setCurrentIndex(
        lab._r2_strategy_combo.findData("dense_boundary_fallback")
    )

    assert action.spec.r2_strategy == "two_sentinel"
    assert isinstance(lab._params_for_rung(1, action.spec), FindCarrierTeeth.Params)
    assert isinstance(lab._params_for_rung(1), TraceCarrierBoundary.Params)


def test_rung_two_total_budget_matches_the_visible_frame_budget(lab) -> None:
    """The visible R2 cap owns both retained R1 and sparse tooth probes."""
    lab._frames_spin.setValue(400)

    spec = lab._run_spec(lab._scenario(*lab._park_um))
    params = lab._params_for_rung(1, spec)

    assert params.total_frames == 400
    assert params.edge.max_frames == FindCarrierTeeth.Params().edge.max_frames
    assert params.edge.max_frames < params.total_frames


def test_rung_two_builds_the_active_trace_recipe_from_visible_scan_controls(lab) -> None:
    """The explicitly selected dense fallback still receives visible scan settings."""
    _select_r2_strategy(lab, "dense_boundary_fallback")
    lab._detector_combo.setCurrentText("BF-S")
    lab._dwell_spin.setValue(20.0)
    lab._pattern_combo.setCurrentText("spiral")
    lab._rays_spin.setValue(7)
    lab._step_spin.setValue(75.0)
    lab._frames_spin.setValue(80)

    params = lab._params_for_rung(1)

    assert isinstance(params, TraceCarrierBoundary.Params)
    assert params.total_frames == 80
    assert params.bootstrap.total_frames == 80
    assert params.bootstrap.first_edge.max_frames == 40
    assert params.bootstrap.second_edge.max_frames == 40
    for edge in (params.bootstrap.first_edge, params.bootstrap.second_edge):
        assert edge.detector == "BF-S"
        assert edge.dwell_time_s == pytest.approx(20e-6)
        assert edge.pattern == "spiral"
        assert edge.rays == 7
        assert edge.step_m == pytest.approx(75 * _UM)
    assert params.trace.detector == "BF-S"
    assert params.trace.dwell_time_s == pytest.approx(20e-6)
    assert params.trace.size_px == lab._scenario(*lab._park_um).size_px
    assert "park" not in params.model_dump(mode="json")


def test_selecting_the_active_trace_never_replaces_the_visible_park(lab) -> None:
    """Park is the acquisition-origin uncertainty, never an R2 recovery knob."""
    original = lab._park_um

    lab._rung_combo.setCurrentIndex(1)

    assert lab._park_um == pytest.approx(original)


def test_trace_step_events_publish_only_a_complete_recipe_generation(lab) -> None:
    """Publishing before ranking would let the GUI mix adjacent recipe generations."""
    _select_r2_strategy(lab, "dense_boundary_fallback")
    lab._active_action = lab._capture_action()
    frame = _edge_frame_at(20 * _UM, -30 * _UM)
    lab._on_acquired(frame)
    posterior = lab._flood_posterior
    graph = lab._boundary_graph
    model = lab._boundary_model
    ranking = lab._boundary_probe_ranking
    assert posterior is not None
    assert graph is not None
    assert model is not None
    assert ranking is not None
    emitted: list[dict[str, object]] = []
    steps = _TraceStepEvents(emitted.append)
    terminal = SimpleNamespace(
        observations=(SimpleNamespace(klass=FrameClass.EDGE),),
        levels=posterior.levels,
    )

    steps(
        Mark(label="trace carrier boundary probe", index=2, fields={"x_m": 1.0, "y_m": 2.0}),
        None,
    )
    steps(
        Acquire(
            settings=lab._params_for_rung(1).trace.scan_settings(),
            detectors=("DF-S",),
            purpose="survey",
        ),
        [frame],
    )
    steps(Compute(label="classify terminal survey frames", fn=lambda: None), terminal)
    steps(Compute(label="build spatial metal posterior", fn=lambda: None), posterior)
    steps(Compute(label="trace carrier boundary graph", fn=lambda: None), graph)
    steps(Compute(label="interpret carrier topology", fn=lambda: None), model)

    assert [event["kind"] for event in emitted] == ["mark", "acquired", "classified"]
    observed_frame = emitted[1]["frame"]
    assert isinstance(observed_frame, Frame)
    assert observed_frame is not frame
    assert observed_frame.data is not frame.data
    np.testing.assert_array_equal(observed_frame.data, frame.data)

    steps(Compute(label="rank carrier boundary probes", fn=lambda: None), ranking)

    assert emitted[-1]["kind"] == "analysis_generation"
    generation = emitted[-1]["generation"]
    assert generation == _RecipeAnalysisGeneration(posterior, graph, model, ranking)

    opaque = object()
    steps(StashFrame(prefix="secret", frame=frame, return_frame_ref=True), opaque)
    assert all(opaque not in event.values() for event in emitted)


def test_two_sentinel_posterior_publishes_without_dense_graph_or_ranking(lab) -> None:
    """Sparse R2 must update the probability map at each probe, not at dense completion."""
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    posterior = lab._flood_posterior
    assert posterior is not None
    emitted: list[dict[str, object]] = []
    steps = _TraceStepEvents(emitted.append)
    observation = FrameObservation(
        klass=FrameClass.EDGE,
        vacuum_fraction=0.45,
        bulk_fraction=0.45,
        thin_fraction=0.10,
        mean=500.0,
        metal_direction=(1.0, 0.0),
    )

    steps(
        Acquire(
            settings=FindCarrierTeeth.Params().edge.scan_settings(),
            detectors=("DF-S",),
            purpose="survey",
        ),
        [_edge_frame_at(40 * _UM, -30 * _UM)],
    )
    steps(Compute(label="classify two-sentinel probe", fn=lambda: None), observation)
    steps(Compute(label="build two-sentinel metal posterior", fn=lambda: None), posterior)

    assert [event["kind"] for event in emitted] == [
        "acquired",
        "classified",
        "analysis_generation",
    ]
    assert emitted[1]["start_index"] == 0
    generation = emitted[-1]["generation"]
    assert generation == _RecipeAnalysisGeneration(
        posterior=posterior,
        graph=None,
        model=None,
        ranking=None,
    )


def test_incremental_classification_colours_its_acquired_stop_not_the_first_one(lab) -> None:
    """A one-frame sparse reply must retain its acquisition index across the Qt seam."""
    for x_m in (20 * _UM, 50 * _UM):
        lab._on_acquired(_edge_frame_at(x_m, -30 * _UM))

    lab._on_classified({"classes": [FrameClass.EDGE], "start_index": 1})

    assert lab._classes == [None, FrameClass.EDGE]
    brushes = [point.brush().color().name() for point in lab._stops_item.points()]
    assert brushes == ["#8b8b8b", "#3fb950"]


def test_two_sentinel_probe_roles_survive_mark_to_acquired_stop(lab) -> None:
    """Dropping probe_role at acquisition would make the sparse policy unreadable."""
    roles = (
        "sentinel_minus",
        "sentinel_plus",
        "main_edge_scout",
        "main_edge_candidate_inward",
        "main_edge_candidate_outward",
        "main_edge_candidate_bisection",
        "main_edge_topology_minus",
        "main_edge_topology_plus",
        "main_edge_root",
        "interval_scout",
        "departure_flank",
        "return_flank",
        "tooth_tip",
        "tooth_tip_outer",
        "ambiguous_gap_confirmation",
    )
    for index, role in enumerate(roles):
        x_m = index * 30 * _UM
        lab._on_stop_acquired(
            {
                "kind": "mark",
                "label": "two-sentinel tooth probe",
                "index": index + 1,
                "fields": {"x_m": x_m, "y_m": -30 * _UM, "probe_role": role},
            }
        )
        lab._on_acquired(_edge_frame_at(x_m, -30 * _UM))
    lab._on_classified([FrameClass.EDGE] * len(roles))

    assert lab._stop_probe_roles == list(roles)
    assert [point.symbol() for point in lab._probe_role_item.points()] == [
        "t",
        "t1",
        "d",
        "s",
        "s",
        "s",
        "t",
        "t1",
        "s",
        "d",
        "s",
        "s",
        "s",
        "s",
        "o",
    ]
    role_colors = [point.pen().color().name() for point in lab._probe_role_item.points()]
    assert role_colors == [
        "#8b8b8b",
        "#8b8b8b",
        "#00bcd4",
        "#e8c547",
        "#e8c547",
        "#e8c547",
        "#7e57c2",
        "#7e57c2",
        "#e8c547",
        "#00bcd4",
        "#e8c547",
        "#e8c547",
        "#e8c547",
        "#e8c547",
        "#d048d0",
    ]
    assert all(
        point.brush().style() == Qt.BrushStyle.NoBrush for point in lab._probe_role_item.points()
    )
    assert all(point.brush().style() != Qt.BrushStyle.NoBrush for point in lab._stops_item.points())


def test_sparse_completion_draws_only_its_measured_main_edge_fit(lab) -> None:
    """Dropping the sparse summary renderer would hide the observed anchor and tangent."""
    now = utc_now()
    result = RecipeResult(
        recipe=FindCarrierTeeth.name,
        started_at=now,
        finished_at=now,
        succeeded=True,
        data_keys=[],
        summary={
            "frames_used": 12,
            "termination": "sparse_window_complete",
            "teeth": [],
            "fallback_reason": None,
            "fallback_frames": 0,
            "main_edge_candidates": [
                {"position": {"x": -50 * _UM, "y": -60 * _UM}},
                {"position": None},
                {"position": {"x": 70 * _UM, "y": 100 * _UM}},
            ],
            "main_edge_fit": {
                "anchor": {"x": 10 * _UM, "y": 20 * _UM},
                "tangent": [0.6, 0.8],
                "candidate_indices": [0, 2],
            },
        },
    )

    lab._on_completed(result)

    anchor_x, anchor_y = lab._sparse_fit_anchor_item.getData()
    tangent_x, tangent_y = lab._sparse_fit_tangent_item.getData()
    np.testing.assert_allclose(anchor_x, [10.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(anchor_y, [20.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(tangent_x, [-50.0, 70.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(tangent_y, [-60.0, 100.0], rtol=0.0, atol=1e-12)

    lab._view_combo.setCurrentText("Flood metal posterior")
    assert lab._sparse_fit_anchor_item.isVisible()
    assert lab._sparse_fit_tangent_item.isVisible()


def test_clearing_a_run_removes_the_sparse_measured_fit(lab) -> None:
    """A world or rung change must not leave the previous run's fitted frame visible."""
    lab._sparse_fit_anchor_item.setData([10.0], [20.0])
    lab._sparse_fit_tangent_item.setData([-50.0, 70.0], [-60.0, 100.0])
    lab._sparse_fit_anchor_item.setVisible(True)
    lab._sparse_fit_tangent_item.setVisible(True)

    lab._clear_run()

    anchor_x, _anchor_y = lab._sparse_fit_anchor_item.getData()
    tangent_x, _tangent_y = lab._sparse_fit_tangent_item.getData()
    assert anchor_x is None or len(anchor_x) == 0
    assert tangent_x is None or len(tangent_x) == 0
    assert not lab._sparse_fit_anchor_item.isVisible()
    assert not lab._sparse_fit_tangent_item.isVisible()


# -- rung 3: walk the flanks of the teeth R2 measured -----------------------------


def _measured_teeth_result(sample) -> RecipeResult:
    """A FindCarrierTeeth result carrying truth-faithful measured geometry.

    Built from the mounted sample's own ground truth, the way the recipe
    tests do: the rendered flank face sits at the post's half-width plus the
    12 µm support ridge.
    """
    boxes = sample.post_shapes
    ux, uy = boxes[0].ux, boxes[0].uy
    nx, ny = -uy, ux
    teeth = []
    for box in boxes:
        base_x, base_y = box.cx - box.half_v * nx, box.cy - box.half_v * ny
        half_face = box.half_u + 12 * _UM
        teeth.append(
            {
                "departure_root": {"x": base_x - half_face * ux, "y": base_y - half_face * uy},
                "return_root": {"x": base_x + half_face * ux, "y": base_y + half_face * uy},
                "width_m": 2.0 * half_face,
            }
        )
    anchor = boxes[0]
    now = utc_now()
    return RecipeResult(
        recipe=FindCarrierTeeth.name,
        started_at=now,
        finished_at=now,
        succeeded=True,
        data_keys=[],
        summary={
            "frames_used": 12,
            "termination": "sparse_window_complete",
            "fallback_reason": None,
            "fallback_frames": 0,
            "teeth": teeth,
            "main_edge_candidates": [
                {"position": teeth[0]["departure_root"]},
                {"position": teeth[-1]["return_root"]},
            ],
            "main_edge_fit": {
                "anchor": {
                    "x": anchor.cx - anchor.half_v * nx,
                    "y": anchor.cy - anchor.half_v * ny,
                },
                "tangent": [ux, uy],
                "outward": [nx, ny],
                "candidate_indices": [0, 1],
            },
        },
    )


def test_rung_three_unlocks_from_measured_teeth_and_relocks_on_world_change(lab) -> None:
    """R3 walks the geometry the last R2 measured — no measurement, no walk."""
    assert not lab.rung_available(2)
    assert "rung 2" in lab._rung_unavailable_reason(2)

    lab._on_completed(_measured_teeth_result(lab._sample))
    assert lab.rung_available(2)
    assert lab._rung_unavailable_reason(2) is None

    # Re-seating the world invalidates the measurement that unlocked it.
    lab._on_world_changed()
    assert not lab.rung_available(2)


def test_a_toothless_r2_result_does_not_unlock_rung_three(lab) -> None:
    """A dense-fallback handoff has no measured teeth for R3 to walk."""
    result = _measured_teeth_result(lab._sample)
    result.summary["teeth"] = []
    lab._on_completed(result)
    assert not lab.rung_available(2)


def test_rung_three_params_are_the_measured_geometry_verbatim(lab) -> None:
    """No scalar reinterpretation: R2's anchors and roots pass through as-is."""
    handoff = _measured_teeth_result(lab._sample)
    lab._on_completed(handoff)

    params = lab._params_for_rung(2)
    assert isinstance(params, InspectFlanks.Params)
    fit = handoff.summary["main_edge_fit"]
    assert params.carrier_line is not None
    assert params.carrier_line.anchor.x == pytest.approx(fit["anchor"]["x"])
    assert params.carrier_line.anchor.y == pytest.approx(fit["anchor"]["y"])
    assert list(params.carrier_line.tangent) == pytest.approx(fit["tangent"])
    assert list(params.carrier_line.outward) == pytest.approx(fit["outward"])
    assert len(params.teeth) == len(handoff.summary["teeth"])
    for tooth, published in zip(params.teeth, handoff.summary["teeth"], strict=True):
        assert tooth.departure_root.x == pytest.approx(published["departure_root"]["x"])
        assert tooth.return_root.y == pytest.approx(published["return_root"]["y"])


def test_rung_three_walks_the_measured_teeth_and_reports_lamellae(qtbot, lab) -> None:
    """The wiring end to end: seed the hand-off, run R3, read the report."""
    lab._on_completed(_measured_teeth_result(lab._sample))
    lab._rung_combo.setCurrentIndex(2)
    _run_and_wait(qtbot, lab)

    report = lab._report.toPlainText()
    assert "inspect_flanks" in report
    assert "lamellae" in report
    assert "truth match" in report

    # Finishing a run restores that run's own controls — the same world the
    # measurement was made in. The finish path must not invalidate it, or
    # rung 3 relocks the moment any run (including R2 itself) completes.
    assert lab.rung_available(2)


def test_recipe_rungs_do_not_rebuild_the_evidence_field_per_frame(lab, monkeypatch) -> None:
    """The flood posterior rebuild is O(frames x domain) on the GUI thread.

    R2 skips it because the sparse recipe publishes its own posterior; R3
    must skip it too — rebuilding after every flank stop froze the window a
    little longer at each of ~90 stops. Only the R1 trial path, whose
    evidence view has no recipe-published substitute, rebuilds per frame.
    """
    calls: list[int] = []
    monkeypatch.setattr(lab, "_refresh_evidence", lambda *a, **k: calls.append(1))

    lab._active_action = SimpleNamespace(rung=2)
    lab._on_acquired(_frame_at(0.0, 0.0))
    assert calls == []

    lab._active_action = SimpleNamespace(rung=1)
    lab._on_acquired(_frame_at(0.0, 0.0))
    assert calls == []

    lab._active_action = SimpleNamespace(rung=0)
    lab._on_acquired(_frame_at(0.0, 0.0))
    assert calls == [1]


def test_only_a_confirmed_sparse_handoff_marks_the_last_probe_as_fallback(lab) -> None:
    """A confirmation probe is not a fallback unless the completed result says it is."""
    lab._on_stop_acquired(
        {
            "kind": "mark",
            "label": "two-sentinel tooth probe",
            "index": 1,
            "fields": {
                "x_m": 20 * _UM,
                "y_m": -30 * _UM,
                "probe_role": "ambiguous_gap_confirmation",
            },
        }
    )
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    assert lab._probe_role_item.points()[0].pen().color().name() == "#d048d0"
    now = utc_now()
    result = RecipeResult(
        recipe=FindCarrierTeeth.name,
        started_at=now,
        finished_at=now,
        succeeded=True,
        data_keys=[],
        summary={
            "frames_used": 1,
            "termination": "fallback_handoff",
            "teeth": [],
            "fallback_reason": "ambiguous_sentinel_pair",
            "fallback_frames": 0,
        },
    )

    lab._on_completed(result)

    assert lab._stop_probe_roles == ["fallback_handoff"]
    assert lab._probe_role_item.points()[0].pen().color().name() == "#d93025"


def test_sparse_result_reports_span_fallback_and_postprocessed_truth(lab) -> None:
    """The recipe summary stays truth-free while the completed Lab report scores it."""
    box = lab._sample.post_shapes[0]
    vx, vy = -box.uy, box.ux
    root_x = box.cx - box.half_v * vx
    root_y = box.cy - box.half_v * vy
    departure = {
        "x": root_x - box.half_u * box.ux,
        "y": root_y - box.half_u * box.uy,
    }
    returning = {
        "x": root_x + box.half_u * box.ux,
        "y": root_y + box.half_u * box.uy,
    }
    summary = {
        "frames_used": 41,
        "first_tooth_frame": 19,
        "termination": "complete",
        "completed_from_m": -990 * _UM,
        "completed_to_m": 990 * _UM,
        "teeth": [
            {
                "departure_root": departure,
                "return_root": returning,
                "width_m": 2 * box.half_u,
            }
        ],
        "fallback_reason": None,
        "fallback_frames": 0,
        "main_edge_candidates": [
            {"position": {"x": -120 * _UM, "y": 0.0}},
            {"position": {"x": 180 * _UM, "y": 0.0}},
        ],
        "main_edge_fit": {
            "anchor": {"x": 0.0, "y": 0.0},
            "tangent": [1.0, 0.0],
            "candidate_indices": [0, 1],
            "hypothesis": "edge_like",
        },
    }
    now = utc_now()
    result = RecipeResult(
        recipe=FindCarrierTeeth.name,
        started_at=now,
        finished_at=now,
        succeeded=True,
        data_keys=[],
        summary=summary,
    )

    lab._on_completed(result)

    report = lab._report.toPlainText()
    assert "first tooth       frame 19" in report
    assert "completed span    -990.0 to 990.0 um (1980.0 um)" in report
    assert "fallback          none (0 frames)" in report
    assert "main-edge proof   edge_like; pair 300.0 um; +190/-190 topology" in report
    assert "truth match       1/4; false positives 0" in report
    assert "truth" not in summary


def test_recipe_generation_is_installed_by_identity_without_gui_reanalysis(
    lab, monkeypatch
) -> None:
    """The R2 viewer must display the recipe answer, not rerun policy locally."""
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    generation = _RecipeAnalysisGeneration(
        lab._flood_posterior,
        lab._boundary_graph,
        lab._boundary_model,
        lab._boundary_probe_ranking,
    )
    assert generation.posterior is not None
    assert generation.graph is not None
    assert generation.model is not None
    assert generation.ranking is not None

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the GUI recomputed recipe analysis")

    monkeypatch.setattr("autoacem.qtui.search_lab.build_spatial_metal_posterior", forbidden)
    monkeypatch.setattr("autoacem.qtui.search_lab.trace_boundary_graph", forbidden)
    monkeypatch.setattr("autoacem.qtui.search_lab.interpret_carrier_topology", forbidden)
    monkeypatch.setattr("autoacem.qtui.search_lab.rank_boundary_probes", forbidden)

    lab._accept_recipe_generation(generation)

    assert lab._flood_posterior is generation.posterior
    assert lab._boundary_graph is generation.graph
    assert lab._boundary_model is generation.model
    assert lab._boundary_probe_ranking is generation.ranking


@pytest.mark.parametrize("view_name", ("Observed metal probability", "Observed boundary support"))
def test_recipe_generation_renders_its_direct_products_without_a_second_field_build(
    lab, view_name: str
) -> None:
    """Real R2 has the recipe posterior only; sparse views must use its direct products."""
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    generation = _RecipeAnalysisGeneration(
        lab._flood_posterior,
        lab._boundary_graph,
        lab._boundary_model,
        lab._boundary_probe_ranking,
    )
    lab._evidence_field = None
    lab._accept_recipe_generation(generation)

    lab._view_combo.setCurrentText(view_name)

    rgba = _displayed_rgba(lab)
    assert rgba.shape[:2] == generation.posterior.domain_mask.shape
    directly_observed = generation.posterior.direct_coverage > 0.0
    assert np.any(directly_observed)
    assert np.all(rgba[..., 3][~directly_observed] == 0)
    assert np.all(rgba[..., 3][directly_observed] > 0)


def test_recipe_generation_status_counts_recipe_inputs_without_a_gui_field_build(lab) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    generation = _RecipeAnalysisGeneration(
        lab._flood_posterior,
        lab._boundary_graph,
        lab._boundary_model,
        lab._boundary_probe_ranking,
    )
    lab._evidence_field = None

    lab._accept_recipe_generation(generation)

    status = lab.statusBar().currentMessage()
    assert f"evidence: {generation.posterior.input_count} inputs" in status
    assert "recipe posterior" in status


def test_rung_two_runs_the_real_engine_and_keeps_its_archive_for_the_lab_session(lab) -> None:
    """Substituting the scripted simulator would leave no inspectable frame series."""
    lab._rung_combo.setCurrentIndex(1)
    lab._set_manual_park((0.0, -110.0))
    lab._frames_spin.setValue(32)
    action = lab._capture_action()
    park_before = lab._park_um
    events: list[dict[str, object]] = []

    result = lab._job_for_rung(action)(events.append, lambda: False)

    assert result.recipe == FindCarrierTeeth.name
    assert result.data_keys
    assert lab._park_um == pytest.approx(park_before)
    infos = tuple(lab._lab_store.describe_series(key) for key in result.data_keys)
    assert sum(info.count for info in infos) > 0
    assert all(info.complete is result.succeeded for info in infos)
    assert sum(event["kind"] == "acquired" for event in events) == sum(info.count for info in infos)
    assert any(event["kind"] == "analysis_generation" for event in events)

    lab._clear_run()

    assert tuple(lab._lab_store.describe_series(key) for key in result.data_keys) == infos


def test_rung_three_is_unavailable_without_a_measurement_at_any_seating(lab) -> None:
    """R3 walks measured geometry only; with none banked it refuses to launch."""
    for degrees in (0.0, 30.0):
        lab._rotation_spin.setValue(degrees)

        assert not lab.rung_available(2)
        with pytest.raises(RuntimeError, match="run rung 2 first"):
            lab._params_for_rung(2)

        lab._rung_combo.setCurrentIndex(2)
        lab._on_run()
        assert lab._worker is None
        assert "run rung 2 first" in lab._report.toPlainText()


def test_each_rung_only_enables_controls_that_reach_its_effective_params(lab) -> None:
    """Each enabled control reaches the selected rung's effective parameters."""
    edge_controls = (
        lab._pattern_combo,
        lab._rays_spin,
        lab._step_spin,
        lab._frames_spin,
    )

    lab._rung_combo.setCurrentIndex(0)
    assert all(control.isEnabled() for control in edge_controls)
    assert not lab._sweep_step_spin.isEnabled()
    assert lab._compare_button.isEnabled()

    lab._rung_combo.setCurrentIndex(1)
    assert all(control.isEnabled() for control in edge_controls)
    assert not lab._sweep_step_spin.isEnabled()
    assert not lab._compare_button.isEnabled()

    lab._rung_combo.setCurrentIndex(2)
    assert not any(control.isEnabled() for control in edge_controls)
    assert not lab._sweep_step_spin.isEnabled()
    lab._set_busy(False)
    assert not lab._compare_button.isEnabled()


def test_an_active_run_locks_every_control_that_can_change_its_execution_context(
    qtbot, lab
) -> None:
    """A worker owns one immutable world, rung, detector, and parameter set."""
    lab._delay_spin.setValue(1000)
    lab._on_run()
    try:
        assert lab._worker is not None
        controls = (
            lab._carrier_combo,
            lab._seed_spin,
            lab._lamella_spin,
            lab._rotation_spin,
            lab._rung_combo,
            lab._pattern_combo,
            lab._rays_spin,
            lab._step_spin,
            lab._frames_spin,
            lab._detector_combo,
            lab._dwell_spin,
            lab._delay_spin,
            lab._sweep_step_spin,
            lab._sweep_span_spin,
            lab._trials_spin,
        )
        assert not any(control.isEnabled() for control in controls)
    finally:
        lab._on_stop()
        qtbot.waitUntil(lambda: lab._worker is None, timeout=30000)


def test_a_world_edit_flushed_while_busy_is_restored_to_the_worker_snapshot(qtbot, lab) -> None:
    """Losing focus to the lock cannot leave controls describing another twin world."""
    assert lab._carrier_name() == "measured-10gm04"
    lab._delay_spin.setValue(1000)
    lab._on_run()
    try:
        vendor = lab._carrier_combo.findData("vendor")
        lab._carrier_combo.setCurrentIndex(vendor)
        assert lab._carrier_name() == "vendor"
    finally:
        lab._on_stop()
        qtbot.waitUntil(lambda: lab._worker is None, timeout=30000)

    assert lab._carrier_name() == "measured-10gm04"
    assert lab._sample.profile.name == "measured-10gm04"


def test_a_late_worker_result_cannot_paint_a_world_selected_after_the_run(qtbot, lab) -> None:
    """Queued results from an old twin must not overwrite a newly seated map."""
    lab._delay_spin.setValue(1000)
    lab._on_run()
    worker = lab._worker
    assert worker is not None
    lab._on_stop()
    qtbot.waitUntil(lambda: lab._worker is None, timeout=30000)

    _pick_carrier(lab, "vendor")
    lab._report.setPlainText("newly selected world")
    stale = TrialOutcome(
        pattern="stale",
        scenario=lab._scenario(*lab._park_um),
        edge_found=True,
        straddles_truth=True,
        frames=1,
        travel_m=0.0,
        anchor_x_m=10 * _UM,
        anchor_y_m=20 * _UM,
        flat_edge_error_m=0.0,
    )

    worker.completed.emit(stale)

    assert lab._report.toPlainText() == "newly selected world"


def test_compare_controls_do_not_offer_an_unused_keep_stops_toggle(lab) -> None:
    """The comparison form exposes only controls with an execution meaning."""
    assert not any(
        checkbox.text() == "Keep stops on the map" for checkbox in lab.findChildren(QCheckBox)
    )


def test_suggested_park_is_contract_legal_vacuum(lab) -> None:
    """The initial park is derived from the profile, not an unsafe literal."""
    x_um, y_um = lab.suggested_park_um

    assert lab._contract_contains(x_um, y_um)
    assert lab._sample_is_vacuum(x_um, y_um)
    assert lab._park_um == pytest.approx((x_um, y_um))


def test_nonzero_rotation_keeps_frame_native_r2_available_and_disables_r3(lab) -> None:
    """A seated map is native R2; only the unimplemented R3 is refused."""
    lab._rotation_spin.setValue(30.0)

    assert lab.rung_available(0)
    assert lab.rung_available(1)
    assert not lab.rung_available(2)
    params = lab._params_for_rung(1)
    assert isinstance(params, FindCarrierTeeth.Params)
    assert params.edge.max_frames <= params.total_frames
    model = lab._rung_combo.model()
    assert model.item(1).isEnabled()
    assert not model.item(2).isEnabled()


def test_rung_two_budget_refusal_happens_before_worker_creation(lab) -> None:
    """An undersized shared R2 budget cannot become a worker-side Pydantic error."""
    lab._frames_spin.setValue(7)
    lab._rung_combo.setCurrentIndex(1)

    lab._on_run()

    assert lab._worker is None
    assert "at least eight frames" in lab._report.toPlainText()


def test_rung_two_minimum_budget_reserves_both_sentinel_frames(lab) -> None:
    """The UI must shrink retained R1 instead of constructing an invalid root budget."""
    lab._frames_spin.setValue(8)

    params = lab._params_for_rung(1)

    assert params.total_frames == 8
    assert params.edge.max_frames == 6


def test_rung_two_ignores_retired_fixed_band_controls(lab) -> None:
    """Active tracing must not quietly inherit the old fixed sweep geometry."""
    lab._frames_spin.setValue(400)
    baseline = lab._params_for_rung(1)
    lab._sweep_span_spin.setValue(50.0)
    lab._sweep_step_spin.setValue(200.0)
    lab._rung_combo.setCurrentIndex(1)

    assert lab._params_for_rung(1) == baseline
    assert not lab._sweep_span_spin.isEnabled()
    assert not lab._sweep_step_spin.isEnabled()


def test_retired_fixed_band_controls_are_not_shown_as_active_r2_inputs(lab) -> None:
    assert not lab._sweep_box.isVisible()


def test_illegal_park_is_refused_before_a_worker_starts(lab) -> None:
    """A radial-corner click must never reach the twin trial runner."""
    lab._park_um = (900.0, 900.0)

    lab._on_run()

    assert lab._worker is None
    assert "outside the survey contract" in lab._report.toPlainText()


def test_park_outside_configured_twin_travel_is_refused_before_a_worker_starts(qtbot) -> None:
    """The Lab preflight intersects the contract with its actual twin travel."""
    window = SearchLabWindow(
        survey_contract=SurveyContract.for_testing(),
        twin_config=_lab_twin_config(stage_travel_m=500 * _UM),
    )
    qtbot.addWidget(window)
    try:
        # Legal in the 990 um contract disc, impossible for this twin's x axis.
        window._park_um = (600.0, 0.0)
        window._on_run()

        assert window._worker is None
        assert "configured twin stage travel" in window._report.toPlainText()
    finally:
        window.close()
        window.deleteLater()


def test_refused_candidate_is_not_drawn_as_an_acquired_stop(qtbot, lab) -> None:
    """A Mark before a refused Move is intent, not a measured search frame."""
    lab._park_um = (-620.0, 520.0)

    _run_and_wait(qtbot, lab)

    envelope = lab._survey_contract.stage_envelope
    assert len(lab._stops) == len(lab._frame_items)
    assert all(
        math.hypot(x_um * _UM - envelope.center_x_m, y_um * _UM - envelope.center_y_m)
        <= envelope.radius_m
        for x_um, y_um in lab._stops
    )
    assert "survey envelope" in lab._report.toPlainText()


def test_the_reference_rings_are_the_disc_and_the_survey_envelope(lab) -> None:
    """Two fixed rulers: the nominal disc and the configured survey envelope."""
    diameters = sorted(d for d, _ring in lab._reference_rings)
    assert diameters == [1980.0, 3000.0]
    for _d, ring in lab._reference_rings:
        xs, ys = ring.getData()
        radii = (xs**2 + ys**2) ** 0.5
        assert radii.max() == pytest.approx(radii.min()), "a ruler ring is centred on (0, 0)"


def test_the_vendor_world_stays_selectable(lab) -> None:
    """DESIGN's numbers were measured on the stand-in, so it stays one click
    away."""
    _pick_carrier(lab, "vendor")
    xs = sorted(box.cx for box in lab._sample.post_shapes)
    assert xs == pytest.approx([-675 * _UM, -225 * _UM, 225 * _UM, 675 * _UM])
    for box in lab._sample.post_shapes:
        x0, y0, x1, y1 = box.aabb()
        assert y0 == pytest.approx(0.0)
        assert y1 == pytest.approx(190 * _UM)
        assert (x1 - x0) == pytest.approx(60 * _UM)
    assert lab._sample.wall_shapes == []


def test_clicking_the_map_moves_the_park(lab) -> None:
    """Parking is a click, because the question is 'what if I start here'."""
    before = lab._park_um
    lab._park_um = (120.0, -80.0)
    lab._draw_park()
    assert lab._park_um != before
    assert "120" in lab._park_label.text()


def test_a_run_streams_its_stops_and_the_classes_it_gave_them(qtbot, lab) -> None:
    """The window animates the plan's own reasoning, not a re-derivation.

    Stops arrive from the recipe's ``Mark`` messages and colours from the
    observations it computed, so what is on screen is what the search
    actually did.
    """
    lab._park_um = (-450.0, 350.0)
    _run_and_wait(qtbot, lab)

    assert len(lab._stops) >= 2
    assert lab._classes, "the run classified nothing"
    assert all(isinstance(klass, FrameClass) for klass in lab._classes)
    # Parked in vacuum above the flat edge, the walk must have seen vacuum and
    # ended on the boundary.
    assert FrameClass.VACUUM in lab._classes
    report = lab._report.toPlainText()
    assert "anchor" in report
    assert "straddles metal and vacuum" in report


def test_the_report_separates_finding_an_edge_from_reaching_a_tooth(qtbot, lab) -> None:
    """The distinction the whole lab exists to keep honest.

    ``find_carrier_edge`` promises a point on the carrier boundary. A post is
    a different achievement, and from a park in open vacuum the search
    usually anchors on the flat edge without ever imaging one — so the report
    says so instead of letting "found the edge" read as "found a site".
    """
    # Vendor world: on the measured grid (-450, 350) hangs right over post 1
    # at x = -456, and a park that descends onto a tooth is the counter-case
    # tested below, not this one.
    _pick_carrier(lab, "vendor")
    lab._park_um = (-450.0, 350.0)
    _run_and_wait(qtbot, lab)

    report = lab._report.toPlainText()
    assert "teeth imaged" in report
    assert "this rung finds the edge, not the posts" in report


def test_parking_on_a_tooth_reports_that_tooth(qtbot, lab) -> None:
    """The counter-case, so the metric is measuring something real."""
    x0, _y0, x1, y1 = lab._sample.post_boxes[1]
    lab._park_um = ((x0 + x1) / 2 / _UM, (y1 / _UM) - 40.0)  # on post 2
    _run_and_wait(qtbot, lab)

    assert "tooth 2" in lab._report.toPlainText()


def test_the_comparison_scores_every_pattern_over_the_same_parks(qtbot, lab) -> None:
    """The test-platform half: one table, every registered pattern, one problem set.

    The row count follows the registry rather than a number written here,
    because that is the property being asserted: DESIGN.md 3.9
    promises that a pattern registered in analysis.search
    appears in this window with no further wiring. A candidate that scores 0%
    still earns its row - that is the measurement, not a reason to hide it.
    """
    lab._trials_spin.setValue(3)
    lab._on_compare()
    qtbot.waitUntil(lambda: lab._sweeper is None, timeout=180000)

    assert lab._table.rowCount() == len(PATTERN_NAMES)
    names = {lab._table.item(row, 0).text() for row in range(lab._table.rowCount())}
    assert names == set(PATTERN_NAMES)
    for row in range(lab._table.rowCount()):
        assert lab._table.item(row, 1).text().endswith("%")  # hit rate
        assert lab._table.item(row, 5).text().endswith("%")  # saw a tooth
        # Scored apart on purpose: reaching a tooth is not finding the window
        # welded to its flank.
        assert lab._table.item(row, 6).text().endswith("%")  # saw a lamella


def test_a_cancelled_run_leaves_no_worker_behind(qtbot, lab) -> None:
    """Stop must actually stop: a live thread outliving the window is a crash."""
    lab._delay_spin.setValue(50)
    lab._on_run()
    qtbot.waitUntil(lambda: len(lab._stops) >= 1, timeout=30000)
    lab._on_stop()
    qtbot.waitUntil(lambda: lab._worker is None, timeout=30000)


def test_stop_after_a_displayed_mark_prevents_the_following_execution(qtbot, lab) -> None:
    """A visible Mark is a cancellation boundary before the next move or scan."""
    from autoacem.qtui import search_lab as search_lab_module

    after_mark: list[str] = []
    already_acquired = _frame_at(20 * _UM, -30 * _UM)

    def job(on_event, _cancelled) -> TrialOutcome:
        on_event({"kind": "acquired", "frame": already_acquired})
        on_event(
            {
                "kind": "mark",
                "label": "before the next move",
                "index": 2,
                "fields": {"x_m": 40 * _UM, "y_m": -30 * _UM},
            }
        )
        after_mark.append("move and acquire")
        return TrialOutcome(
            pattern="should-not-complete",
            scenario=lab._scenario(*lab._park_um),
            edge_found=True,
            straddles_truth=True,
            frames=2,
            travel_m=20 * _UM,
            anchor_x_m=40 * _UM,
            anchor_y_m=-30 * _UM,
            flat_edge_error_m=0.0,
        )

    action = lab._capture_action()
    worker = search_lab_module._SearchWorker(job, delay_s=0.2)
    lab._active_action = action
    lab._worker = worker
    worker.stopped_at.connect(lab._on_active_stop_acquired)
    worker.acquired.connect(lab._on_active_acquired)
    worker.completed.connect(lab._on_active_completed)
    worker.failed.connect(lab._on_active_failed)
    worker.finished.connect(lab._on_worker_finished)
    lab._set_busy(True)
    worker.start()

    qtbot.waitUntil(lambda: bool(lab._pending_marks), timeout=30000)
    assert len(lab._frame_items) == 1
    lab._on_stop()
    qtbot.waitUntil(lambda: lab._worker is None, timeout=30000)

    assert after_mark == []
    assert len(lab._stops) == len(lab._frame_items) == 1
    assert lab._report.toPlainText().startswith("stopped")


def test_stop_during_an_inflight_acquisition_keeps_its_returned_frame(qtbot, lab) -> None:
    """Stop has one-frame latency, but must never hide a frame that completed."""
    from autoacem.qtui import search_lab as search_lab_module

    acquisition_started = threading.Event()
    release_acquisition = threading.Event()
    returned_frame = _edge_frame_at(40 * _UM, -30 * _UM)
    park_before = lab._park_um

    def job(on_event, cancelled) -> TrialOutcome:
        on_event(
            {
                "kind": "mark",
                "label": "in-flight frame",
                "index": 1,
                "fields": {"x_m": 40 * _UM, "y_m": -30 * _UM},
            }
        )
        acquisition_started.set()
        release_acquisition.wait(timeout=30)
        on_event({"kind": "acquired", "frame": returned_frame})
        if cancelled():
            raise SearchCancelled("search cancelled at plan message boundary")
        raise AssertionError("the test must request Stop before the next message")

    action = lab._capture_action()
    worker = search_lab_module._SearchWorker(job, delay_s=0.0)
    lab._active_action = action
    lab._worker = worker
    worker.stopped_at.connect(lab._on_active_stop_acquired)
    worker.acquired.connect(lab._on_active_acquired)
    worker.completed.connect(lab._on_active_completed)
    worker.failed.connect(lab._on_active_failed)
    worker.finished.connect(lab._on_worker_finished)
    lab._set_busy(True)
    worker.start()
    qtbot.waitUntil(acquisition_started.is_set, timeout=30000)
    qtbot.waitUntil(lambda: bool(lab._pending_marks), timeout=30000)

    try:
        lab._on_stop()
    finally:
        release_acquisition.set()

    qtbot.waitUntil(lambda: lab._worker is None, timeout=30000)
    assert len(lab._stops) == len(lab._frame_items) == 1
    assert lab._report.toPlainText().startswith("stopped")
    flood = lab._flood_posterior
    assert flood is not None
    assert flood.resolved
    assert np.all(flood.flood_support[flood.domain_mask] > 0.0)
    assert lab._park_um == pytest.approx(park_before)
    terminal_report = lab._report.toPlainText()
    for view_name in ("Flood metal posterior", "Flood sampling confidence"):
        lab._view_combo.setCurrentText(view_name)
        assert lab._evidence_item.isVisible()
        assert lab._report.toPlainText() == terminal_report


def test_stopping_a_search_replaces_running_with_a_stopped_partial_result(qtbot, lab) -> None:
    """Cancellation is terminal, rather than leaving a live-looking report behind."""
    lab._delay_spin.setValue(1000)
    lab._on_run()
    qtbot.waitUntil(lambda: bool(lab._pending_marks), timeout=30000)
    assert lab._report.toPlainText() == "running…"

    lab._on_stop()
    qtbot.waitUntil(lambda: lab._worker is None, timeout=30000)

    report = lab._report.toPlainText()
    assert "stopped" in report
    assert "partial" in report


def test_stopping_a_comparison_reaches_the_current_trial_boundary(qtbot, lab, monkeypatch) -> None:
    """Comparison passes Stop into its live trial rather than waiting for its return."""
    entered = threading.Event()

    def cancellable_sweep(*_args, cancelled, **_settings) -> dict[str, SweepRow]:
        entered.set()
        while not cancelled():
            threading.Event().wait(0.01)
        raise SearchCancelled("search cancelled at plan message boundary")

    monkeypatch.setattr("autoacem.qtui.search_lab.sweep", cancellable_sweep)
    lab._on_compare()
    qtbot.waitUntil(entered.is_set, timeout=30000)

    lab._on_stop()
    qtbot.waitUntil(lambda: lab._sweeper is None, timeout=30000)

    assert lab._report.toPlainText().startswith("stopped")


def test_close_refuses_to_destroy_a_window_while_a_delayed_worker_remains(qtbot, lab) -> None:
    """A failed QThread.wait means cancellation is still in progress, not safe destruction."""
    from autoacem.qtui import search_lab as search_lab_module

    started = threading.Event()
    release = threading.Event()

    def blocked_job(on_event, _cancelled) -> None:
        started.set()
        release.wait(timeout=30)
        on_event({"kind": "mark", "label": "delayed", "index": 1, "fields": {}})

    worker = search_lab_module._SearchWorker(blocked_job, delay_s=0.0)
    lab._worker = worker
    worker.finished.connect(lab._on_worker_finished)
    worker.start()
    qtbot.waitUntil(started.is_set, timeout=30000)

    try:
        assert lab.close() is False
        assert lab._worker is worker
        assert worker.isRunning()
    finally:
        release.set()

    qtbot.waitUntil(lambda: lab._worker is None, timeout=30000)
    assert "stopped" in lab._report.toPlainText()
    assert lab.close() is True


@pytest.mark.parametrize("context", ("carrier", "detector", "park"))
def test_context_changes_invalidate_completed_report_and_comparison_table(
    qtbot, lab, context: str
) -> None:
    """A displayed result must not claim to describe a different world or park."""
    _show_completed_results(lab)

    if context == "carrier":
        _pick_carrier(lab, "vendor")
    elif context == "detector":
        lab._detector_combo.setCurrentText("BF-S")
    else:
        point = lab._plot.getPlotItem().vb.mapViewToScene(QPointF(120.0, -80.0))

        class MapClick:
            def scenePos(self) -> QPointF:
                return point

        lab._on_map_clicked(MapClick())

    assert lab._report.toPlainText() == ""
    assert lab._table.rowCount() == 0


@pytest.mark.parametrize(
    "control",
    (
        "pattern",
        "rays",
        "search_step",
        "frame_budget",
        "dwell",
        "delay",
        "map_step",
        "map_span",
        "trials",
        "rung",
    ),
)
def test_execution_control_edits_invalidate_completed_outputs(lab, control: str) -> None:
    """Visible results never claim the immutable action after one of its inputs changes."""
    _show_completed_results(lab)
    result_line = pg.PlotDataItem([0.0, 1.0], [0.0, 1.0])
    lab._plot.addItem(result_line)
    lab._result_items.append(result_line)

    if control == "pattern":
        lab._pattern_combo.setCurrentText("ray")
    elif control == "rays":
        lab._rays_spin.setValue(lab._rays_spin.value() + 1)
    elif control == "search_step":
        lab._step_spin.setValue(lab._step_spin.value() + 5.0)
    elif control == "frame_budget":
        lab._frames_spin.setValue(lab._frames_spin.value() - 1)
    elif control == "dwell":
        lab._dwell_spin.setValue(lab._dwell_spin.value() + 1.0)
    elif control == "delay":
        lab._delay_spin.setValue(lab._delay_spin.value() + 1)
    elif control == "map_step":
        lab._sweep_step_spin.setValue(lab._sweep_step_spin.value() + 1.0)
    elif control == "map_span":
        lab._sweep_span_spin.setValue(lab._sweep_span_spin.value() + 100.0)
    elif control == "trials":
        lab._trials_spin.setValue(lab._trials_spin.value() + 1)
    else:
        lab._rung_combo.setCurrentIndex(1)

    assert lab._report.toPlainText() == ""
    assert lab._table.rowCount() == 0
    assert lab._result_items == []


def test_the_console_summons_the_lab_from_its_twin_menu(qtbot, tmp_path) -> None:
    """The operator's path in: a top-level Twin menu, its own window.

    The lab must not borrow the console's microscope - that is what makes it
    safe to open mid-session on a real column - so this also checks the two
    hold different instruments.
    """
    from pathlib import Path

    from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
    from autoacem.qtui.console import ConsoleWindow

    config = SiteConfig(
        name="qtui-search-lab",
        backend=TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2),
        data=DataConfig(root=Path(tmp_path) / "outputs"),
        survey=SurveyContract.for_testing(),
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        menus = [action.text() for action in window.menuBar().actions()]
        assert "Twin" in menus

        window._on_open_search_lab()
        lab = window._search_lab
        qtbot.addWidget(lab)
        assert isinstance(lab, SearchLabWindow)
        assert lab.isVisible()
        assert lab.window() is not window.window(), "the lab is its own window"
        assert lab._survey_contract == config.survey

        # Asking twice raises the same window rather than opening a second.
        window._on_open_search_lab()
        assert window._search_lab is lab

        lab.close()
        lab.deleteLater()
    finally:
        window.close()
        window.deleteLater()


def test_a_console_that_cannot_serve_the_lab_falls_back_to_the_shipped_fixture(
    qtbot, tmp_path
) -> None:
    """A column console's Twin menu still opens the Lab, on the dev twin fixture.

    On site the console runs the autoscript config, which carries no survey
    contract and no twin half-grid backend - and the Lab is hardware-free, so
    holding it hostage to what the console is connected to helped nobody. The
    menu now falls back to configs/twin-half-grid.yaml, the same default the
    standalone command uses, and the status bar names the world it opened on.
    """
    from pathlib import Path

    from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig, load_config
    from autoacem.qtui.console import ConsoleWindow, _twin_lab_config_path

    config = SiteConfig(
        name="qtui-column-like",
        backend=TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2),
        data=DataConfig(root=Path(tmp_path) / "outputs"),
        survey=None,  # a real column's config: no contract to serve the Lab
    )
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    try:
        window._on_open_search_lab()
        lab = window._search_lab
        qtbot.addWidget(lab)
        assert isinstance(lab, SearchLabWindow)
        assert lab.isVisible()

        fixture_path = _twin_lab_config_path()
        assert fixture_path is not None, "the shipped fixture must be locatable"
        fixture = load_config(fixture_path)
        assert lab._survey_contract == fixture.survey, "the Lab runs the fixture's contract"
        message = window.statusBar().currentMessage()
        assert fixture_path.name in message, "the operator is told which world opened"

        lab.close()
        lab.deleteLater()
    finally:
        window.close()
        window.deleteLater()


def test_the_standalone_command_actually_builds_the_window(qtbot, monkeypatch) -> None:
    """`autoacem search-lab` must run, not just parse.

    This path shipped once with a bad import - load_theme_preference lives in
    qtui.theme, not qtui.preferences - and `--help` never touched it, because
    argparse returns before the body runs. So the test drives the body and
    stubs only the blocking event loop.
    """
    from PySide6.QtWidgets import QApplication

    from autoacem.cli import main

    built: list[object] = []
    real_exec = QApplication.exec

    def fake_exec(self) -> int:
        # Whatever the command built is on screen by now; close it instead of
        # blocking forever, and prove the window is the lab.
        built.extend(w for w in QApplication.topLevelWidgets() if isinstance(w, SearchLabWindow))
        for window in built:
            window.close()
        return 0

    monkeypatch.setattr(QApplication, "exec", fake_exec)
    try:
        assert main(["search-lab"]) == 0
    finally:
        monkeypatch.setattr(QApplication, "exec", real_exec)
    assert built, "the command returned without ever building a lab window"
    for window in built:
        window.deleteLater()


def test_the_standalone_command_refuses_a_hardware_configuration(tmp_path, capsys) -> None:
    """The Lab must not treat a real-column config as a request to open hardware."""
    from autoacem.cli import main

    config_path = tmp_path / "hardware.yaml"
    config_path.write_text(
        """\
name: hardware-config
backend:
  kind: autoscript
  host: microscope.example.test
survey:
  revision: test-v1
  stage_envelope:
    center_x_m: 0.0
    center_y_m: 0.0
    radius_m: 0.00099
  budget:
    default_total_frames: 80
    maximum_total_frames: 400
"""
    )

    assert main(["search-lab", "--config", str(config_path)]) == 1
    assert "requires a twin backend configuration" in capsys.readouterr().err


def test_the_map_is_built_from_the_frames_the_run_actually_acquired(qtbot, lab) -> None:
    """Not a drawing of the carrier — the real DF-S counts, where the stage was.

    One image item per frame at true scale, rather than one resampled
    composite: a walk spans millimetres at 0.35 um/px and a full canvas of
    that is hundreds of megabytes of mostly-empty picture.
    """
    lab._park_um = (-620.0, 520.0)
    _run_and_wait(qtbot, lab)

    assert len(lab._frame_items) == len(lab._stops), "every stop must leave a frame"
    assert lab._frame_span is not None
    low, high = lab._frame_span
    assert high > low, "the frames carry real contrast"
    # Every frame shares one set of levels, so the map reads as one image.
    for item in lab._frame_items:
        assert tuple(item.levels) == pytest.approx((low, high))
    # A frame sits at its own stage position, one survey FOV across. setRect
    # places it by transform, so the pixel-space boundingRect has to be
    # mapped into view coordinates before it means micrometres.
    first = lab._frame_items[0]
    rect = first.mapRectToView(first.boundingRect())
    assert rect.width() == pytest.approx(22.4, abs=0.1)  # um
    assert rect.height() == pytest.approx(22.4, abs=0.1)
    assert rect.center().x() == pytest.approx(lab._stops[0][0], abs=0.5)
    assert rect.center().y() == pytest.approx(lab._stops[0][1], abs=0.5)


def test_acquired_frame_builds_a_read_only_spatial_evidence_field(lab) -> None:
    lab._active_action = lab._capture_action()
    first = _frame_at(20 * _UM, -30 * _UM)
    second = _frame_at(20 * _UM, -8 * _UM)

    lab._on_acquired(first)
    lab._on_acquired(second)

    assert lab._evidence_frames == [first, second]
    assert lab._evidence_field is not None
    assert lab._evidence_field.coverage.sum() > 0


def test_acquired_edge_frame_builds_a_contract_sized_flood(lab) -> None:
    lab._active_action = lab._capture_action()

    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))

    flood = lab._flood_posterior
    assert flood is not None
    assert flood.domain_mask.sum() > 50_000
    assert np.all(flood.flood_support[flood.domain_mask] > 0.0)
    assert np.count_nonzero(flood.direct_coverage) < flood.domain_mask.sum()


def test_flood_domain_comes_from_the_contract_and_never_from_park(qtbot) -> None:
    contract = SurveyContract(
        revision="offset-flood-v1",
        stage_envelope=CircleXY(
            center_x_m=180 * _UM,
            center_y_m=-140 * _UM,
            radius_m=800 * _UM,
        ),
        budget=SurveyBudgetPolicy(default_total_frames=80, maximum_total_frames=400),
    )
    window = SearchLabWindow(survey_contract=contract, twin_config=_lab_twin_config())
    qtbot.addWidget(window)
    try:
        window._park_um = (-400.0, 300.0)
        window._active_action = window._capture_action()
        window._on_acquired(_edge_frame_at(180 * _UM, -140 * _UM))
        first = window._flood_posterior
        assert first is not None
        first_geometry = (
            first.origin_x_m,
            first.origin_y_m,
            first.cell_size_m,
            first.domain_mask.copy(),
        )

        window._clear_run()
        window._park_um = (600.0, -100.0)
        window._active_action = window._capture_action()
        window._on_acquired(_edge_frame_at(180 * _UM, -140 * _UM))
        second = window._flood_posterior
        assert second is not None

        assert first_geometry[0] == pytest.approx(-620 * _UM)
        assert first_geometry[1] == pytest.approx(-940 * _UM)
        assert first_geometry[2] == pytest.approx(800 * _UM / 256.0)
        assert second.origin_x_m == pytest.approx(first_geometry[0])
        assert second.origin_y_m == pytest.approx(first_geometry[1])
        assert second.cell_size_m == pytest.approx(first_geometry[2])
        np.testing.assert_array_equal(second.domain_mask, first_geometry[3])
    finally:
        window.close()
        window.deleteLater()


def test_flood_cell_size_never_undersamples_retained_frames(lab) -> None:
    lab._active_action = lab._capture_action()

    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM, pixel_size_m=8.0 * _UM))

    flood = lab._flood_posterior
    assert flood is not None
    assert flood.cell_size_m == pytest.approx(8.0 * _UM)


def test_inferred_boundary_graph_selector_follows_the_flood_views(lab) -> None:
    assert [lab._view_combo.itemText(index) for index in range(lab._view_combo.count())] == [
        "Acquired frames over carrier",
        "Acquired frames only",
        "Carrier only",
        "Observed metal probability",
        "Observed boundary support",
        "Flood metal posterior",
        "Flood sampling confidence",
        "Inferred boundary graph",
    ]


def test_inferred_boundary_graph_state_rebuilds_after_each_frame_and_clears(lab) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))

    first_fingerprint = _boundary_analysis_fingerprint(lab)

    lab._on_acquired(_edge_frame_at(55 * _UM, -30 * _UM))

    assert _boundary_analysis_fingerprint(lab) != first_fingerprint

    lab._clear_run()

    assert lab._boundary_graph is None
    assert lab._boundary_model is None
    assert lab._boundary_probe_ranking is None
    assert set(lab._boundary_arc_items) == {
        "confirmed",
        "hypothesized",
        "frontier",
        "domain_truncated",
    }
    assert all(
        not _finite_plot_polylines(_boundary_arc_plot_items(lab, status))
        for status in lab._boundary_arc_items
    )
    for item in (
        lab._boundary_frontier_item,
        lab._boundary_corner_item,
        lab._boundary_tooth_item,
        lab._boundary_tooth_root_item,
        lab._boundary_probe_item,
    ):
        x_values, y_values = item.getData()
        assert x_values is None or len(x_values) == 0
        assert y_values is None or len(y_values) == 0


def test_inferred_boundary_graph_refresh_is_independent_of_live_park(lab) -> None:
    """Park is mount/beam uncertainty, not an inference coordinate input."""
    lab._active_action = lab._capture_action()
    for x_um in (-60.0, -20.0, 20.0, 60.0):
        lab._on_acquired(_edge_frame_at(x_um * _UM, -30 * _UM))
    before = _boundary_analysis_fingerprint(lab)

    lab._park_um = (-730.0, 610.0)
    lab._refresh_evidence()

    after = _boundary_analysis_fingerprint(lab)
    assert after == before


def test_inferred_boundary_graph_refresh_uses_only_captured_evidence(lab, monkeypatch) -> None:
    """The integration seam passes actual stage/FOV and never asks twin truth for geometry."""
    lab._active_action = lab._capture_action()
    frame = _edge_frame_at(35 * _UM, -45 * _UM)
    lab._on_acquired(frame)
    before = _boundary_analysis_fingerprint(lab)
    captured: dict[str, object] = {}
    from autoacem.qtui.search_lab import rank_boundary_probes as real_rank

    def capture_rank(evidence, graph, model, domain, current_stage, config):
        captured.update(domain=domain, current_stage=current_stage, config=config)
        return real_rank(evidence, graph, model, domain, current_stage, config)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("boundary inference consulted a live world/truth input")

    lab._redraw_timer.stop()
    with monkeypatch.context() as isolated:
        isolated.setattr("autoacem.qtui.search_lab.rank_boundary_probes", capture_rank)
        isolated.setattr(lab, "_rotation_rad", forbidden)
        isolated.setattr("autoacem.qtui.search_lab.grid_profile", forbidden)
        isolated.setattr(type(lab._sample), "carrier_silhouette_m", forbidden)
        lab._park_um = (810.0, -740.0)

        lab._refresh_evidence()

    assert _boundary_analysis_fingerprint(lab) == before
    stage = captured["current_stage"]
    assert isinstance(stage, StagePosition)
    assert (stage.x, stage.y) == pytest.approx((frame.metadata.stage.x, frame.metadata.stage.y))
    domain = captured["domain"]
    assert domain == lab._inference_domain
    config = captured["config"]
    assert config.field_of_view_m == pytest.approx(frame.metadata.field_of_view_m)
    assert config.discovery_resolution_m == pytest.approx(frame.metadata.field_of_view_m)


def test_boundary_analysis_failure_retains_posterior_without_mixed_generation(
    lab, monkeypatch
) -> None:
    """A derived-analysis bug cannot erase frames or publish half of a new generation."""
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    assert _boundary_analysis_fingerprint(lab)
    lab._report.setPlainText("terminal recipe report")

    def fail_topology(*_args, **_kwargs):
        raise RuntimeError("synthetic topology failure")

    monkeypatch.setattr("autoacem.qtui.search_lab.interpret_carrier_topology", fail_topology)
    lab._on_acquired(_edge_frame_at(55 * _UM, -30 * _UM))

    assert lab._flood_posterior is not None
    assert lab._flood_posterior.input_count == 2
    assert lab._boundary_graph is None
    assert lab._boundary_model is None
    assert lab._boundary_probe_ranking is None
    assert lab._boundary_analysis_error == "RuntimeError: synthetic topology failure"
    assert "boundary analysis failed" in lab.statusBar().currentMessage()
    assert lab._report.toPlainText() == "terminal recipe report"


def test_inferred_boundary_graph_renders_measured_tooth_and_corner_geometry(lab) -> None:
    """Tooth width and paths are public measurements, not profile-shaped decorations."""
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    base = lab._boundary_model
    assert isinstance(base, CarrierBoundaryModel)
    departure = StagePosition(x=101 * _UM, y=-37 * _UM)
    returned = StagePosition(x=113 * _UM, y=-28 * _UM)
    departure_flank = np.array(((101, -37), (97, -20), (94, -9)), dtype=float) * _UM
    tip = np.array(((94, -9), (100, -2), (108, 2)), dtype=float) * _UM
    return_flank = np.array(((108, 2), (112, -13), (113, -28)), dtype=float) * _UM
    width_m = math.hypot(
        float(returned.x) - float(departure.x),
        float(returned.y) - float(departure.y),
    )
    tooth = BoundaryTooth(
        departure_root=departure,
        return_root=returned,
        departure_flank_points_m=departure_flank,
        tip_points_m=tip,
        return_flank_points_m=return_flank,
        width_m=width_m,
        height_m=39 * _UM,
        confidence=0.82,
    )
    corner = BoundaryCorner(
        position=StagePosition(x=97 * _UM, y=-20 * _UM),
        arc_index=0,
        point_index=1,
        signed_turn_rad=math.radians(61.0),
        persistent_scales_m=(8 * _UM, 16 * _UM),
    )
    lab._boundary_model = CarrierBoundaryModel(
        main_edge=base.main_edge,
        corners=(corner,),
        teeth=(tooth,),
        ambiguous_arc_indices=base.ambiguous_arc_indices,
        analysis_digest=base.analysis_digest,
        complete=False,
    )

    lab._view_combo.setCurrentText("Inferred boundary graph")

    tooth_paths = _finite_plot_polylines((lab._boundary_tooth_item,))
    assert len(tooth_paths) == 3
    for rendered, expected in zip(
        tooth_paths,
        (departure_flank / _UM, tip / _UM, return_flank / _UM),
        strict=True,
    ):
        np.testing.assert_array_equal(rendered, expected)
    root_x, root_y = lab._boundary_tooth_root_item.getData()
    np.testing.assert_array_equal(
        np.column_stack((root_x, root_y)),
        np.array(((101.0, -37.0), (113.0, -28.0))),
    )
    corner_x, corner_y = lab._boundary_corner_item.getData()
    np.testing.assert_array_equal(
        np.column_stack((corner_x, corner_y)),
        np.array(((97.0, -20.0),)),
    )
    assert f"[{width_m / _UM:.1f}] um" in lab._boundary_status()
    assert lab._evidence_item.zValue() < lab._boundary_tooth_item.zValue() < lab._path.zValue()
    assert lab._boundary_probe_item.zValue() < lab._path.zValue() < lab._stops_item.zValue()


def test_flood_view_renders_the_whole_disk_and_neutral_unresolved_prior(lab) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    flood = lab._flood_posterior
    assert flood is not None
    assert flood.posterior_mean is not None

    # First exercise the sparse renderer: switching must replace its alpha
    # semantics rather than leaving unobserved in-domain cells transparent.
    lab._view_combo.setCurrentText("Observed metal probability")
    lab._view_combo.setCurrentText("Flood metal posterior")
    rgba = _displayed_rgba(lab)

    assert np.all(rgba[..., 3][~flood.domain_mask] == 0)
    assert np.all(rgba[..., 3][flood.domain_mask] > 0)

    lab._clear_run()
    lab._active_action = lab._capture_action()
    lab._on_acquired(_frame_at(20 * _UM, -30 * _UM))
    unresolved = lab._flood_posterior
    assert unresolved is not None
    assert unresolved.posterior_mean is None
    unresolved_rgba = _displayed_rgba(lab)
    np.testing.assert_array_equal(
        unresolved_rgba[..., :3][unresolved.domain_mask],
        np.full((unresolved.domain_mask.sum(), 3), 128, dtype=np.uint8),
    )
    assert np.all(unresolved_rgba[..., 3][unresolved.domain_mask] > 0)


def test_flood_confidence_brightness_decays_and_marks_direct_coverage(lab) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    flood = lab._flood_posterior
    assert flood is not None

    lab._view_combo.setCurrentText("Flood sampling confidence")
    rgba = _displayed_rgba(lab)
    direct_index = np.unravel_index(np.argmax(flood.direct_coverage), flood.direct_coverage.shape)
    far_support = np.where(flood.domain_mask, flood.sampling_confidence, np.inf)
    far_index = np.unravel_index(np.argmin(far_support), far_support.shape)
    direct_rgb = rgba[direct_index][:3].astype(float)
    far_rgb = rgba[far_index][:3].astype(float)

    luminance_weights = np.array([0.2126, 0.7152, 0.0722])
    assert direct_rgb @ luminance_weights > far_rgb @ luminance_weights
    assert rgba[direct_index][3] > rgba[far_index][3]
    assert direct_rgb.max() == direct_rgb.min()
    assert far_rgb.max() == far_rgb.min()


def test_flood_confidence_display_luminance_is_globally_monotonic(lab) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    flood = lab._flood_posterior
    assert flood is not None

    lab._view_combo.setCurrentText("Flood sampling confidence")
    rgba = _displayed_rgba(lab)
    confidence = flood.sampling_confidence[flood.domain_mask]
    luminance = rgba[..., :3][flood.domain_mask] @ np.array([0.2126, 0.7152, 0.0722])
    order = np.argsort(confidence, kind="stable")

    assert np.all(np.diff(luminance[order]) >= 0.0)


@pytest.mark.parametrize("view_name", ("Flood metal posterior", "Flood sampling confidence"))
def test_flood_views_hide_truth_and_raw_tiles_but_preserve_report(lab, view_name: str) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    lab._report.setPlainText("terminal recipe report")

    lab._view_combo.setCurrentText(view_name)

    assert not lab._image.isVisible()
    assert all(not item.isVisible() for item in lab._frame_items)
    assert all(not item.isVisible() for item in lab._post_items)
    assert lab._evidence_item.isVisible()
    assert lab._report.toPlainText() == "terminal recipe report"


def test_flood_status_reports_domain_and_provenance(lab) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))

    status = lab.statusBar().currentMessage()
    assert "flood radius 990 um" in status
    assert "length" in status
    assert "prior 0.5" in status
    assert "cell size 3.867 um" in status
    assert "1 inputs" in status
    assert "0 excluded" in status
    assert "direct coverage" in status
    assert "%" in status
    assert "boundary arcs" in status
    assert "0 measured teeth" in status
    assert "unresolved inradius" in status
    assert "next " in status
    assert lab._boundary_graph.input_digest[:8] in status
    assert lab._boundary_graph.config_digest[:8] in status
    assert lab._boundary_model.analysis_digest[:8] in status


def test_mounted_carrier_outline_is_visible_only_in_the_posterior_mode(lab) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_edge_frame_at(20 * _UM, -30 * _UM))
    result_line = pg.PlotDataItem([0.0, 1.0], [0.0, 1.0])
    lab._plot.addItem(result_line)
    lab._result_items.append(result_line)
    lab._anchor_item.setData([2.0], [3.0])
    lab._anchor_item.setVisible(True)
    lab._report.setPlainText("terminal recipe report")
    park_before = lab._park_um

    expected_visibility = {
        "Acquired frames over carrier": False,
        "Acquired frames only": False,
        "Carrier only": False,
        "Observed metal probability": False,
        "Observed boundary support": False,
        "Flood metal posterior": True,
        "Flood sampling confidence": False,
    }
    posterior_bytes = None
    for view_name, visible in expected_visibility.items():
        lab._view_combo.setCurrentText(view_name)
        assert lab._flood_truth_outline.isVisible() is visible
        if view_name in ("Flood metal posterior", "Flood sampling confidence"):
            assert not result_line.isVisible()
            assert not lab._anchor_item.isVisible()
        if view_name == "Flood metal posterior":
            current = np.asarray(lab._evidence_item.image).tobytes()
            if posterior_bytes is None:
                posterior_bytes = current
            else:
                assert current == posterior_bytes

    lab._view_combo.setCurrentText("Flood metal posterior")
    assert np.asarray(lab._evidence_item.image).tobytes() == posterior_bytes
    outline = lab._flood_truth_outline
    assert isinstance(outline, pg.PlotDataItem)
    assert outline.zValue() == pytest.approx(7.0)
    assert lab._evidence_item.zValue() < outline.zValue() < lab._path.zValue()
    assert outline.opts.get("fillLevel") is None
    assert not any(isinstance(child, pg.TextItem) for child in outline.childItems())
    assert outline.curve.opts["pen"].style() == Qt.PenStyle.DashLine
    assert outline.curve.opts["pen"].widthF() <= 1.5
    assert not lab._image.isVisible()
    assert all(not item.isVisible() for item in lab._post_items)
    assert all(not item.isVisible() for item in lab._frame_items)
    assert all(not item.isVisible() for item in lab._result_items)
    assert not lab._anchor_item.isVisible()
    assert lab._report.toPlainText() == "terminal recipe report"
    assert lab._park_um == pytest.approx(park_before)
    assert "carrier reference" in lab._legend_text()
    assert "mounted carrier silhouette" in lab._legend_tooltip()
    assert "never an inference input" in lab._legend_tooltip()
    assert "posterior uses acquired frames only" in lab.statusBar().currentMessage()

    lab._view_combo.setCurrentText("Carrier only")
    assert lab._anchor_item.isVisible()
    assert result_line.isVisible()


def test_empty_posterior_view_names_the_display_only_reference(lab) -> None:
    lab._view_combo.setCurrentText("Flood metal posterior")

    status = lab.statusBar().currentMessage()
    assert "mounted twin carrier reference" in status
    assert "not an inference input" in status
    assert "posterior uses acquired frames only" in status


def test_13_degree_outline_matches_the_sample_api_exactly(qtbot) -> None:
    rotation = math.radians(13.0)
    window = SearchLabWindow(
        survey_contract=SurveyContract.for_testing(),
        twin_config=_lab_twin_config(
            carrier_rotation_rad=rotation,
            mount_offset_x_m=83 * _UM,
            mount_offset_y_m=-47 * _UM,
        ),
    )
    qtbot.addWidget(window)
    try:
        window._view_combo.setCurrentText("Flood metal posterior")
        xs, ys = window._flood_truth_outline.getData()
        expected = np.asarray(window._sample.carrier_silhouette_m()) / _UM

        np.testing.assert_array_equal(np.asarray(xs), expected[:, 0])
        np.testing.assert_array_equal(np.asarray(ys), expected[:, 1])

        window._clear_run()
        cleared_xs, cleared_ys = window._flood_truth_outline.getData()
        np.testing.assert_array_equal(np.asarray(cleared_xs), expected[:, 0])
        np.testing.assert_array_equal(np.asarray(cleared_ys), expected[:, 1])
    finally:
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("view_name", ("Observed metal probability", "Observed boundary support"))
def test_unresolved_observed_coverage_is_visible_without_fabricated_evidence(
    lab, view_name: str
) -> None:
    lab._active_action = lab._capture_action()
    lab._on_acquired(_frame_at(20 * _UM, -30 * _UM))
    field = lab._evidence_field
    assert field is not None
    assert not field.resolved
    assert field.metal_probability is None
    assert field.boundary_strength is None

    lab._view_combo.setCurrentText(view_name)

    alpha = np.asarray(lab._evidence_item.image)[..., 3].T
    assert np.any(alpha[field.coverage > 0] > 0)
    assert np.all(alpha[field.coverage == 0] == 0)


def test_evidence_view_hides_truth_and_raw_frame_layers(lab) -> None:
    lab._view_combo.setCurrentText("Observed metal probability")

    assert not lab._image.isVisible()
    assert all(not item.isVisible() for item in lab._frame_items)
    assert all(not item.isVisible() for item in lab._post_items)
    assert lab._evidence_item.isVisible()


def test_empty_evidence_view_reports_unresolved_observations(lab) -> None:
    lab._view_combo.setCurrentText("Observed metal probability")

    status = lab.statusBar().currentMessage()
    assert "evidence: 0 inputs" in status
    assert "polarity dark" in status
    assert "levels unresolved" in status
    assert "cell size 0 um" in status


def test_the_view_switches_between_the_drawn_carrier_and_the_real_frames(qtbot, lab) -> None:
    """Both pictures stay available: what we know, and what the column saw."""
    lab._park_um = (-620.0, 520.0)
    _run_and_wait(qtbot, lab)
    assert lab._frame_items

    lab._view_combo.setCurrentIndex(2)  # carrier only
    assert not any(item.isVisible() for item in lab._frame_items)
    assert lab._image.opacity() == pytest.approx(0.85)

    lab._view_combo.setCurrentIndex(1)  # frames only
    assert all(item.isVisible() for item in lab._frame_items)
    assert lab._image.opacity() == pytest.approx(0.0)

    lab._view_combo.setCurrentIndex(0)  # frames over a dimmed carrier
    assert all(item.isVisible() for item in lab._frame_items)
    assert lab._image.opacity() == pytest.approx(0.30)


def test_zoom_to_frames_frames_the_walk(qtbot, lab) -> None:
    """The frames are specks at full extent; the zoom is how you read them."""
    lab._park_um = (-620.0, 520.0)
    _run_and_wait(qtbot, lab)

    lab._zoom_whole()
    wide = lab._plot.getPlotItem().vb.viewRange()[0]
    lab._zoom_to_frames()
    tight = lab._plot.getPlotItem().vb.viewRange()[0]
    assert (tight[1] - tight[0]) < (wide[1] - wide[0])


def test_native_r2_display_draws_frame_axes_and_physical_flank_spans(lab) -> None:
    """A rotated tooth is rendered as its two-dimensional flank span, never x width."""
    run, frame, tooth = _native_map_run()

    lab._on_completed(run)

    lines = [item for item in lab._result_items if isinstance(item, pg.PlotDataItem)]
    assert lines
    assert not any(isinstance(item, pg.InfiniteLine) for item in lab._result_items)

    origin_um = (float(frame.origin.x) / _UM, float(frame.origin.y) / _UM)
    tangent = (frame.tangent_x, frame.tangent_y)
    outward = (frame.outward_x, frame.outward_y)

    def endpoints(item: pg.PlotDataItem) -> tuple[tuple[float, float], tuple[float, float]]:
        xs, ys = item.getData()
        assert len(xs) == len(ys) == 2
        return (float(xs[0]), float(ys[0])), (float(xs[1]), float(ys[1]))

    edge_lines = []
    axis_lines = []
    for line in lines:
        first, second = endpoints(line)
        dx, dy = second[0] - first[0], second[1] - first[1]
        length = math.hypot(dx, dy)
        if length == 0.0:
            continue
        direction = (dx / length, dy / length)
        collinear_with_tangent = abs(direction[0] * tangent[0] + direction[1] * tangent[1])
        if (
            collinear_with_tangent > 0.999
            and min(
                (first[0] - origin_um[0]) * tangent[0] + (first[1] - origin_um[1]) * tangent[1],
                (second[0] - origin_um[0]) * tangent[0] + (second[1] - origin_um[1]) * tangent[1],
            )
            < 0.0
        ):
            edge_lines.append((first, second))
        if math.hypot(first[0] - origin_um[0], first[1] - origin_um[1]) < 1e-6:
            axis_lines.append(direction)

    assert edge_lines, "R2 shows a finite edge line through the carrier frame"
    assert any(
        direction[0] * tangent[0] + direction[1] * tangent[1] > 0.999 for direction in axis_lines
    )
    assert any(
        direction[0] * outward[0] + direction[1] * outward[1] > 0.999 for direction in axis_lines
    )

    left = (float(tooth.left_flank.point.x) / _UM, float(tooth.left_flank.point.y) / _UM)
    right = (float(tooth.right_flank.point.x) / _UM, float(tooth.right_flank.point.y) / _UM)
    flank_lines = [endpoints(line) for line in lines]
    assert any({first, second} == {left, right} for first, second in flank_lines), (
        "the plotted segment has the measured two-dimensional flank endpoints"
    )
    dx = right[0] - left[0]
    dy = right[1] - left[1]
    assert math.hypot(dx, dy) == pytest.approx(tooth.width_m / _UM)
    assert abs(dx) < tooth.width_m / _UM - 4.0
    assert "flank span" in lab._report.toPlainText()


@pytest.mark.parametrize("rotation_degrees", (0.0, 30.0, 45.0))
def test_measured_profile_untouched_controls_run_r2_at_any_seating(qtbot, rotation_degrees) -> None:
    """Every seating reaches the same rotation-native active recipe contract."""
    window = SearchLabWindow(
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        twin_config=_lab_twin_config(
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=math.radians(rotation_degrees),
            stage_travel_m=2e-3,
        ),
    )
    qtbot.addWidget(window)
    try:
        assert window._pattern_combo.currentText() == "ray_geometric"
        assert window._step_spin.value() == pytest.approx(200.0)
        assert window._frames_spin.value() == 400
        assert window._sweep_step_spin.value() == pytest.approx(50.0)
        assert window._sweep_span_spin.value() == pytest.approx(
            MapCarrierEdge.Params().span_m / _UM
        )
        assert window._park_um == pytest.approx(window.suggested_park_um)
        initial_park = window._park_um
        window._rung_combo.setCurrentIndex(1)

        assert window._park_um == pytest.approx(initial_park)
        assert "automatic vacuum default" in window._park_label.text()
        assert window._pattern_combo.currentText() == "ray_geometric"
        assert window._step_spin.value() == pytest.approx(200.0)
        assert window._frames_spin.value() == 400
        params = window._params_for_rung(1)
        assert isinstance(params, FindCarrierTeeth.Params)
        assert params.posterior_cell_count == 512
        assert window._capture_action().spec.effective_twin_config().carrier_rotation_rad == (
            pytest.approx(math.radians(rotation_degrees))
        )
        assert not window._sweep_step_spin.isEnabled()
        assert not window._sweep_span_spin.isEnabled()
    finally:
        window.close()
        window.deleteLater()


def test_manual_13_degree_r2_keeps_park_out_of_geometry_and_recovery(qtbot) -> None:
    """The selected physical origin is fixed and never enters analysis parameters."""
    window = _rotated_13_degree_lab(qtbot)
    try:
        window._set_manual_park((207.0, 66.0))
        action = window._capture_action()
        params = window._params_for_rung(1, action.spec)

        assert action.spec.scenario.metal_appearance == "dark"
        assert action.spec.scenario.rotation_rad == pytest.approx(math.radians(13.0))
        assert window._park_um == pytest.approx((207.0, 66.0))
        assert "park" not in params.model_dump(mode="json")
        assert params.posterior_cell_count == 512
    finally:
        window.close()
        window.deleteLater()


def test_inferred_boundary_graph_view_renders_public_stage_geometry_only(qtbot) -> None:
    """Graph mode is a semantic overlay on the posterior, never twin truth."""
    window = _rotated_13_degree_lab(qtbot)
    try:
        window._set_manual_park((207.0, 66.0))
        window._active_action = window._capture_action()
        for x_um in (-60.0, -20.0, 20.0, 60.0):
            window._on_acquired(_edge_frame_at(x_um * _UM, -30 * _UM))
        window._refresh_evidence()
        generation = _RecipeAnalysisGeneration(
            window._flood_posterior,
            window._boundary_graph,
            window._boundary_model,
            window._boundary_probe_ranking,
        )
        window._evidence_field = None
        window._accept_recipe_generation(generation)
        window._report.setPlainText("terminal recipe report")
        graph = window._boundary_graph
        model = window._boundary_model
        ranking = window._boundary_probe_ranking
        assert isinstance(graph, BoundaryGraph)
        assert isinstance(model, CarrierBoundaryModel)
        assert isinstance(ranking, BoundaryProbeRanking)
        assert ranking.probes

        result_line = pg.PlotDataItem([0.0, 1.0], [0.0, 1.0])
        window._plot.addItem(result_line)
        window._result_items.append(result_line)
        window._anchor_item.setData([2.0], [3.0])
        window._anchor_item.setVisible(True)
        terminal_report = window._report.toPlainText()
        analysis_before = _boundary_analysis_fingerprint(window)
        window._view_combo.setCurrentText("Flood metal posterior")
        posterior_bytes = np.asarray(window._evidence_item.image).tobytes()

        window._view_combo.setCurrentText("Inferred boundary graph")

        assert window._view_combo.currentText() == "Inferred boundary graph"
        assert window._evidence_item.isVisible()
        assert np.asarray(window._evidence_item.image).tobytes() == posterior_bytes
        assert not window._image.isVisible()
        assert not window._flood_truth_outline.isVisible()
        assert all(not item.isVisible() for item in window._frame_items)
        assert all(not item.isVisible() for item in window._post_items)
        assert all(not item.isVisible() for item in window._result_items)
        assert not window._anchor_item.isVisible()
        assert set(window._boundary_arc_items) == {
            "confirmed",
            "hypothesized",
            "frontier",
            "domain_truncated",
        }

        for status in window._boundary_arc_items:
            expected = tuple(arc.points_m / _UM for arc in graph.arcs if arc.status == status)
            items = _boundary_arc_plot_items(window, status)
            actual = _finite_plot_polylines(items)
            assert len(actual) == len(expected)
            for rendered, public_points in zip(actual, expected, strict=True):
                np.testing.assert_allclose(rendered, public_points, rtol=0.0, atol=1e-12)
            if expected:
                assert items and all(item.isVisible() for item in items)
            else:
                assert not items or all(not item.isVisible() for item in items)

        confirmed_items = _boundary_arc_plot_items(window, "confirmed")
        hypothesized_items = _boundary_arc_plot_items(window, "hypothesized")
        frontier_items = _boundary_arc_plot_items(window, "frontier")
        for item in confirmed_items if _finite_plot_polylines(confirmed_items) else ():
            pen = item.curve.opts["pen"]
            color = pen.color()
            assert pen.style() == Qt.PenStyle.SolidLine
            assert color.green() > max(color.red(), color.blue())
        for item in hypothesized_items if _finite_plot_polylines(hypothesized_items) else ():
            pen = item.curve.opts["pen"]
            color = pen.color()
            assert pen.style() == Qt.PenStyle.DashLine
            assert min(color.red(), color.green()) > color.blue()
        for item in frontier_items if _finite_plot_polylines(frontier_items) else ():
            color = item.curve.opts["pen"].color()
            assert color.red() > max(color.green(), color.blue())

        frontier_vertices = np.array(
            [
                (vertex.position.x / _UM, vertex.position.y / _UM)
                for vertex in graph.vertices
                if vertex.kind == "frontier"
            ],
            dtype=np.float64,
        )
        frontier_x, frontier_y = window._boundary_frontier_item.getData()
        rendered_frontiers = np.column_stack((frontier_x, frontier_y))
        np.testing.assert_allclose(
            rendered_frontiers,
            frontier_vertices,
            rtol=0.0,
            atol=1e-12,
        )

        first_probe = ranking.probes[0]
        probe_x, probe_y = window._boundary_probe_item.getData()
        np.testing.assert_allclose(
            np.column_stack((probe_x, probe_y)),
            np.array(((first_probe.position.x / _UM, first_probe.position.y / _UM),)),
            rtol=0.0,
            atol=1e-12,
        )
        probe_pen = window._boundary_probe_item.opts["pen"]
        probe_color = probe_pen.color()
        assert min(probe_color.green(), probe_color.blue()) > probe_color.red()
        assert window._boundary_probe_item.opts["brush"].style() == Qt.BrushStyle.NoBrush
        for item in (window._boundary_frontier_item, window._boundary_probe_item):
            assert item.isVisible()
        assert _boundary_analysis_fingerprint(window) == analysis_before
        assert window._report.toPlainText() == terminal_report

        window._view_combo.setCurrentText("Flood metal posterior")

        assert all(
            not item.isVisible()
            for status in window._boundary_arc_items
            for item in _boundary_arc_plot_items(window, status)
        )
        for item in (
            window._boundary_frontier_item,
            window._boundary_corner_item,
            window._boundary_tooth_item,
            window._boundary_tooth_root_item,
            window._boundary_probe_item,
        ):
            assert not item.isVisible()
        assert _boundary_analysis_fingerprint(window) == analysis_before
        assert window._report.toPlainText() == terminal_report
    finally:
        window.close()
        window.deleteLater()


def test_automatic_13_degree_r2_uses_the_same_world_park_as_rung_one(qtbot) -> None:
    """Selecting active tracing cannot swap in a truth-derived edge-gap origin."""
    window = _rotated_13_degree_lab(qtbot)
    try:
        window._rung_combo.setCurrentIndex(0)
        automatic_park = window._park_um
        window._rung_combo.setCurrentIndex(1)

        assert window._park_mode == "automatic vacuum default"
        assert window._park_um == pytest.approx(automatic_park)
        assert window._capture_action().spec.scenario.metal_appearance == "dark"
    finally:
        window.close()
        window.deleteLater()


def test_manual_park_is_not_replaced_when_measured_r2_is_selected(lab) -> None:
    """An explicit map click must win over the automatic R2 edge-gap seed."""
    manual_park = (120.0, -80.0)
    lab._set_manual_park(manual_park)

    lab._rung_combo.setCurrentIndex(1)

    assert lab._park_um == pytest.approx(manual_park)
    assert "manual" in lab._park_label.text()


def test_world_rotation_keeps_the_manual_acquisition_origin_fixed(lab) -> None:
    """Theta is an uncontrolled world fact; it cannot become a Park recovery move."""
    manual_park = (120.0, -80.0)
    lab._set_manual_park(manual_park)
    lab._rung_combo.setCurrentIndex(1)

    # A rung change stays in the same world, so the explicit operator choice wins.
    assert lab._park_um == pytest.approx(manual_park)
    assert lab._park_mode == "manual"

    lab._rotation_spin.setValue(30.0)

    assert lab._park_um == pytest.approx(manual_park)
    assert lab._contract_contains(*lab._park_um)
    assert lab._automatic_park_um is None
    assert lab._park_mode == "manual"
    assert "manual" in lab._park_label.text()


@pytest.mark.parametrize("rotation_degrees", (0.0, 30.0, 45.0))
def test_retired_r2_span_cannot_change_rotation_native_trace_params(
    qtbot, rotation_degrees
) -> None:
    """Rotation reaches the twin; the retired fixed-band geometry reaches nothing."""
    contract = SurveyContract.for_testing(radius_m=2e-3)
    window = SearchLabWindow(
        survey_contract=contract,
        twin_config=_lab_twin_config(
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=math.radians(rotation_degrees),
            lamella_count=0,
            stage_travel_m=2e-3,
        ),
    )
    qtbot.addWidget(window)
    try:
        window._rung_combo.setCurrentIndex(1)
        before = window._params_for_rung(1)
        window._sweep_step_spin.setValue(200.0)
        window._sweep_span_spin.setValue(50.0)
        after = window._params_for_rung(1)

        assert after == before
        assert window._capture_action().spec.effective_twin_config().carrier_rotation_rad == (
            pytest.approx(math.radians(rotation_degrees))
        )
    finally:
        window.close()
        window.deleteLater()


def test_the_flank_inspector_reads_both_channels_from_one_scan(qtbot) -> None:
    """The inspector is the lamella test made visible, and it is twin-only.

    Both detectors come out of the same scan (a column records several STEM
    signals at once), so the confirming channel costs no extra frame and no
    extra dose.
    """
    from autoacem.qtui.flank_inspector import FlankInspectorWindow

    window = FlankInspectorWindow()
    qtbot.addWidget(window)
    try:
        targets = [window._target_combo.itemText(i) for i in range(window._target_combo.count())]
        assert targets[0] == "lamella 1"
        assert any("flank" in name for name in targets)

        # On a window: a bump, with square corners and a thin ledge.
        window._target_combo.setCurrentIndex(0)
        report = window._report.toPlainText()
        assert "bump 1" in report
        assert "corner ramp" in report
        assert "no bump accepted" not in report

        # On a bare stretch of flank: nothing, from the same code path.
        bare = next(i for i, name in enumerate(targets) if "flank" in name)
        window._target_combo.setCurrentIndex(bare)
        assert "no bump accepted" in window._report.toPlainText()
    finally:
        window.close()
        window.deleteLater()


def test_the_lab_keeps_rung_two_independent_after_running_rung_one(qtbot, lab) -> None:
    """R2 starts from the same Park and its own evidence, never an R1 scalar carry."""
    _pick_carrier(lab, "vendor")
    lab._park_um = (-450.0, 350.0)

    # Rung 1: the edge search, scored against ground truth as before.
    lab._rung_combo.setCurrentIndex(0)
    _run_and_wait(qtbot, lab)
    assert "anchor" in lab._report.toPlainText()

    park_after_r1 = lab._park_um
    lab._rung_combo.setCurrentIndex(1)
    params = lab._params_for_rung(1)
    assert isinstance(params, FindCarrierTeeth.Params)
    assert lab._park_um == pytest.approx(park_after_r1)
    assert "fixed visible Park" in lab._carry_label.text()
    assert lab._result_items == []

    # R3 stays visibly unavailable: an R1 anchor is not a teeth measurement.
    lab._rung_combo.setCurrentIndex(2)
    lab._on_run()
    assert lab._worker is None
    assert "run rung 2 first" in lab._report.toPlainText()


def test_active_trace_has_no_fixed_map_sweep_step(lab) -> None:
    """R2 chooses evidence-ranked probes rather than a tooth-width-dependent band."""
    _select_r2_strategy(lab, "dense_boundary_fallback")
    params = lab._params_for_rung(1)
    assert "step_m" not in params.model_dump(mode="json")
    assert params.analysis.discovery_resolution_m is None


def test_retired_map_sweep_span_does_not_reach_active_trace(lab) -> None:
    baseline = lab._params_for_rung(1)
    lab._sweep_span_spin.setValue(50.0)
    assert lab._params_for_rung(1) == baseline


def test_active_trace_domain_comes_from_the_full_contract_not_a_map_span(lab) -> None:
    _select_r2_strategy(lab, "dense_boundary_fallback")
    params = lab._params_for_rung(1)
    assert "span_m" not in params.model_dump(mode="json")
    assert params.analysis.domain_cell_count == 512


def test_r3_refuses_to_start_without_any_scalar_handoff(qtbot, lab) -> None:
    """The retired scalar R2-to-R3 route cannot be revived by UI state."""
    lab._rung_combo.setCurrentIndex(2)
    lab._on_run()
    assert lab._worker is None, "nothing should have been started"
    assert "run rung 2 first" in lab._report.toPlainText()


def _drawn_outlines(lab) -> list[list[tuple[float, float]]]:
    """The ground-truth rectangles currently on the map, as corners in um.

    Each outline is drawn as a closed five-point loop, so the repeated first
    corner is dropped here — the test is about the rectangle, not the pen.
    """
    outlines = []
    for item in lab._post_items:
        if isinstance(item, pg.PlotDataItem):
            xs, ys = item.getData()
            outlines.append([(float(x), float(y)) for x, y in zip(xs[:-1], ys[:-1], strict=True)])
    return outlines


def _corners_um(box) -> list[tuple[float, float]]:
    return [(cx / _UM, cy / _UM) for cx, cy in box.corners()]


def _sorted_flat(points: list[tuple[float, float]]) -> list[float]:
    """Corners as one comparable sequence, independent of where the loop starts."""
    return [value for corner in sorted(points) for value in corner]


def test_the_ground_truth_outlines_follow_the_seated_carrier(lab) -> None:
    """A grid glued in at an angle is drawn at that angle, corners and all.

    The underlay was already rotation-native — ``HalfGridSample.render``
    transforms into the carrier frame at its head — but the truth drawn on top
    was read from ``post_boxes``/``lamella_boxes``, which refuse a seated
    carrier rather than hand back a hull up to 2.74x the true area. So the map
    could show a rotated carrier carrying no ground truth at all, and ground
    truth is the half an operator picks a park by.
    """
    lab._rotation_spin.setValue(30.0)

    # Draw order: teeth, then end walls, then windows — all OrientedBoxes,
    # all turned with the carrier.
    expected = [*lab._sample.post_shapes, *lab._sample.wall_shapes, *lab._sample.lamella_shapes]
    drawn = _drawn_outlines(lab)
    assert len(drawn) == len(expected)
    for outline, box in zip(drawn, expected, strict=True):
        assert _sorted_flat(outline) == pytest.approx(_sorted_flat(_corners_um(box)))
    # A seated rectangle has no side parallel to a stage axis; an axis-aligned
    # hull drawn in its place would, which is the failure this rules out.
    tooth = drawn[0]
    for corner, following in zip(tooth, tooth[1:] + tooth[:1], strict=True):
        assert abs(corner[0] - following[0]) > 1e-9
        assert abs(corner[1] - following[1]) > 1e-9


def test_the_run_uses_the_world_the_map_is_showing(lab) -> None:
    """The angle on the map is the angle the twin is built at, or the map lies.

    This window's standing promise is that a headless ``bench-search``
    reproduces anything it shows. A seating angle that reaches the drawing and
    not the run breaks that promise silently: the operator reads a seated
    carrier and the search hunts an unrotated one.
    """
    lab._rotation_spin.setValue(25.0)

    scenario = lab._scenario(-450.0, 350.0)
    assert scenario.rotation_rad == pytest.approx(math.radians(25.0))
    # The world's morphology reaches the run the same way its seating does.
    assert scenario.carrier == "measured-10gm04"
    _pick_carrier(lab, "vendor")
    assert lab._scenario(-450.0, 350.0).carrier == "vendor"


def test_the_comparison_compares_on_the_seated_carrier(lab) -> None:
    """The sweep rebuilds every Scenario field by field, so it can drop one.

    The CLI can go wrong the same way: a banner formatted from the argument
    over a population that never received it.
    """
    lab._rotation_spin.setValue(-40.0)

    scenarios = lab._comparison_scenarios(3)

    assert len(scenarios) == 3
    for scenario in scenarios:
        assert scenario.rotation_rad == pytest.approx(math.radians(-40.0))
        # The same rebuilt-field-by-field shape can drop the carrier too.
        assert scenario.carrier == "measured-10gm04"


def test_comparison_parks_follow_the_mounted_rotated_edge_and_are_all_legal(qtbot) -> None:
    """Comparison starts use the same shifted, seated world that the twin executes."""
    contract = SurveyContract.for_testing(radius_m=700 * _UM)
    twin_config = _lab_twin_config(
        carrier="vendor",
        mount_offset_x_m=200 * _UM,
        mount_offset_y_m=-100 * _UM,
        carrier_rotation_rad=math.radians(30.0),
        stage_travel_m=500 * _UM,
    )
    window = SearchLabWindow(survey_contract=contract, twin_config=twin_config)
    qtbot.addWidget(window)
    try:
        scenarios = window._comparison_scenarios(16)

        assert scenarios == window._comparison_scenarios(16)
        assert len(scenarios) == 16
        assert all(
            window._contract_contains(scenario.park_x_m / _UM, scenario.park_y_m / _UM)
            for scenario in scenarios
        )
        (x0, y0), (x1, y1) = window._sample.flat_edge_segment_m()
        midpoint = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        tangent_x, tangent_y = x1 - x0, y1 - y0
        tangent_length = math.hypot(tangent_x, tangent_y)
        tangent_x /= tangent_length
        tangent_y /= tangent_length
        normal_x, normal_y = -tangent_y, tangent_x
        for scenario in scenarios:
            dx = scenario.park_x_m - midpoint[0]
            dy = scenario.park_y_m - midpoint[1]
            along_edge = dx * tangent_x + dy * tangent_y
            away_from_edge = dx * normal_x + dy * normal_y
            assert -600 * _UM <= along_edge <= 600 * _UM
            assert -200 * _UM <= away_from_edge <= 600 * _UM
    finally:
        window.close()
        window.deleteLater()


def test_seating_the_carrier_at_a_new_angle_drops_native_r2_rendering(qtbot, lab) -> None:
    """A displayed native frame belongs to its original world and is cleared on reseating."""
    run, _frame, _tooth = _native_map_run()
    lab._on_completed(run)
    assert lab._result_items

    lab._rotation_spin.setValue(15.0)

    assert lab._result_items == []
    assert lab._report.toPlainText() == ""
    assert lab.rung_available(1)


def test_rung_two_does_not_reinterpret_a_park_on_a_measured_tooth(lab) -> None:
    """Even a difficult acquisition origin is an input to acquisition only."""
    assert lab._carrier_name() == "measured-10gm04"
    lab._set_manual_park((-450.0, 350.0))
    lab._rung_combo.setCurrentIndex(1)
    params = lab._params_for_rung(1)

    assert lab._park_um == pytest.approx((-450.0, 350.0))
    assert "park" not in params.model_dump(mode="json")
    assert isinstance(params, FindCarrierTeeth.Params)


def test_flood_truth_outline_contains_the_real_uneven_teeth(lab) -> None:
    """The display-only reference keeps every measured tooth at its true width."""
    assert lab._carrier_name() == "measured-10gm04"
    silhouette = np.asarray(lab._sample.carrier_silhouette_m())
    xs, ys = lab._flood_truth_outline.getData()
    np.testing.assert_allclose(np.column_stack((xs, ys)), silhouette / _UM, rtol=0.0, atol=1e-12)
    assert sorted(box.half_u * 2.0 / _UM for box in lab._sample.post_shapes) == pytest.approx(
        [51.0, 56.0, 108.0, 110.0]
    )
