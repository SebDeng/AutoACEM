from __future__ import annotations

import inspect
import math
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from autoacem import analysis
from autoacem.analysis import CarrierLevels, spatial_boundary
from autoacem.analysis.spatial_boundary import (
    BoundaryArc,
    BoundaryGraph,
    BoundaryGraphConfig,
    BoundaryVertex,
    trace_boundary_graph,
)
from autoacem.analysis.spatial_flood import SpatialMetalPosterior
from autoacem.instrument.types import StagePosition

_DIGEST = "1" * 64


def _coordinates(
    shape: tuple[int, int],
    *,
    cell_size_m: float = 1.0,
    origin_x_m: float | None = None,
    origin_y_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    rows, columns = shape
    if origin_x_m is None:
        origin_x_m = -0.5 * columns * cell_size_m
    if origin_y_m is None:
        origin_y_m = -0.5 * rows * cell_size_m
    x_m = origin_x_m + cell_size_m * (np.arange(columns) + 0.5)
    y_m = origin_y_m + cell_size_m * (np.arange(rows) + 0.5)
    return np.meshgrid(x_m, y_m)[0], np.meshgrid(x_m, y_m)[1], origin_x_m, origin_y_m


def _analytic_field(
    probability_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    shape: tuple[int, int] = (16, 16),
    cell_size_m: float = 1.0,
    domain_mask: np.ndarray | None = None,
    direct_coverage: np.ndarray | None = None,
    direct_probability: np.ndarray | None | object = ...,  # ``None`` is meaningful.
    sampling_confidence: np.ndarray | None = None,
    input_digest: str = _DIGEST,
) -> SpatialMetalPosterior:
    x_m, y_m, origin_x_m, origin_y_m = _coordinates(shape, cell_size_m=cell_size_m)
    probability = np.asarray(probability_fn(x_m, y_m), dtype=np.float64)
    if probability.shape != shape:
        probability = np.broadcast_to(probability, shape).copy()
    if domain_mask is None:
        domain_mask = np.ones(shape, dtype=bool)
    else:
        domain_mask = np.asarray(domain_mask, dtype=bool)
    posterior = np.where(domain_mask, probability, np.nan)
    if direct_coverage is None:
        direct_coverage = domain_mask.astype(np.float64)
    if direct_probability is ...:
        direct_probability = np.where(domain_mask, probability, np.nan)
    elif direct_probability is not None:
        direct_probability = np.where(domain_mask, direct_probability, np.nan)
    if sampling_confidence is None:
        sampling_confidence = domain_mask.astype(np.float64)
    flood_support = np.where(domain_mask, 2.0, 0.0)
    classification_confidence = np.where(
        domain_mask,
        sampling_confidence * np.abs(2.0 * posterior - 1.0),
        0.0,
    )
    boundary_strength = np.where(domain_mask, 0.0, np.nan)
    orientation_tensor = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
    orientation_tensor[domain_mask] = 0.0
    return SpatialMetalPosterior(
        origin_x_m=origin_x_m,
        origin_y_m=origin_y_m,
        cell_size_m=cell_size_m,
        domain_mask=domain_mask,
        posterior_mean=posterior,
        flood_support=flood_support,
        sampling_confidence=sampling_confidence,
        classification_confidence=classification_confidence,
        direct_coverage=direct_coverage,
        direct_metal_probability=direct_probability,
        direct_boundary_strength=boundary_strength,
        direct_orientation_tensor=orientation_tensor,
        levels=CarrierLevels(vacuum=0.0, bulk=1.0),
        length_scale_m=2.0 * cell_size_m,
        prior_precision=0.1,
        input_count=1,
        exclusions=(),
        input_digest=input_digest,
    )


def _circle_mask(shape: tuple[int, int], radius_m: float) -> np.ndarray:
    x_m, y_m, _, _ = _coordinates(shape)
    return np.hypot(x_m, y_m) <= radius_m


def _all_points(graph: BoundaryGraph) -> np.ndarray:
    if not graph.arcs:
        return np.empty((0, 2), dtype=np.float64)
    return np.concatenate([arc.points_m for arc in graph.arcs])


def _component_count(graph: BoundaryGraph) -> int:
    adjacency: dict[int, set[int]] = {}
    for arc in graph.arcs:
        first, last = arc.vertex_ids
        adjacency.setdefault(first, set()).add(last)
        adjacency.setdefault(last, set()).add(first)
    remaining = set(adjacency)
    count = 0
    while remaining:
        count += 1
        stack = [remaining.pop()]
        while stack:
            for neighbour in adjacency[stack.pop()]:
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    stack.append(neighbour)
    return count


def _linear_probability(signed_distance: np.ndarray) -> np.ndarray:
    return np.clip(0.5 + 0.25 * signed_distance, 0.0, 1.0)


@pytest.mark.parametrize(
    ("probability_fn", "fixed_axis", "normal", "tangent"),
    [
        (lambda x, y: _linear_probability(x), 0, (1.0, 0.0), (0.0, -1.0)),
        (lambda x, y: _linear_probability(y), 1, (0.0, 1.0), (1.0, 0.0)),
    ],
)
def test_straight_boundaries_have_stage_geometry_and_vacuum_to_metal_normals(
    probability_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    fixed_axis: int,
    normal: tuple[float, float],
    tangent: tuple[float, float],
) -> None:
    graph = trace_boundary_graph(_analytic_field(probability_fn))

    assert _component_count(graph) == 1
    points = _all_points(graph)
    np.testing.assert_allclose(points[:, fixed_axis], 0.0, atol=1e-12)
    confirmed = [arc for arc in graph.arcs if arc.status == "confirmed"]
    assert confirmed
    for arc in graph.arcs:
        displacements = np.diff(arc.points_m, axis=0)
        mean_tangents = arc.tangents[:-1] + arc.tangents[1:]
        traversal_left = np.column_stack((-displacements[:, 1], displacements[:, 0]))
        mean_normals = arc.vacuum_to_metal_normals[:-1] + arc.vacuum_to_metal_normals[1:]
        assert np.all(np.sum(displacements * mean_tangents, axis=1) > 0.0)
        assert np.all(np.sum(traversal_left * mean_normals, axis=1) > 0.0)
    for arc in confirmed:
        expected_normals = np.broadcast_to(normal, arc.vacuum_to_metal_normals.shape)
        expected_tangents = np.broadcast_to(tangent, arc.tangents.shape)
        np.testing.assert_allclose(arc.vacuum_to_metal_normals, expected_normals, atol=1e-12)
        np.testing.assert_allclose(arc.tangents, expected_tangents, atol=1e-12)
        left_normals = np.column_stack((-arc.tangents[:, 1], arc.tangents[:, 0]))
        assert np.all(np.sum(left_normals * arc.vacuum_to_metal_normals, axis=1) > 0.999)


def test_l_corner_is_one_connected_contour_without_a_global_normal_gate() -> None:
    field = _analytic_field(lambda x, y: _linear_probability(np.minimum(x, y)))
    graph = trace_boundary_graph(field)

    assert _component_count(graph) == 1
    points = _all_points(graph)
    assert np.any((np.abs(points[:, 0]) < 1e-12) & (points[:, 1] > 2.0))
    assert np.any((np.abs(points[:, 1]) < 1e-12) & (points[:, 0] > 2.0))
    assert np.min(np.hypot(points[:, 0], points[:, 1])) <= field.cell_size_m


def test_two_closed_metal_islands_remain_disconnected() -> None:
    def probability(x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        left = 2.25 - np.hypot(x_m + 4.0, y_m)
        right = 1.75 - np.hypot(x_m - 4.0, y_m)
        return _linear_probability(np.maximum(left, right))

    graph = trace_boundary_graph(_analytic_field(probability, shape=(24, 24)))

    assert _component_count(graph) == 2
    assert len(graph.arcs) == 2
    assert all(arc.status == "confirmed" for arc in graph.arcs)
    assert all(arc.vertex_ids[0] == arc.vertex_ids[-1] for arc in graph.arcs)


def _saddle_field(probabilities: tuple[float, float, float, float]) -> SpatialMetalPosterior:
    # Public array order is rows bottom-to-top: LL, LR, then UL, UR.
    lower_left, lower_right, upper_right, upper_left = probabilities
    values = np.array([[lower_left, lower_right], [upper_left, upper_right]])
    return _analytic_field(
        lambda x, y: values,
        shape=(2, 2),
        direct_coverage=np.zeros((2, 2)),
        direct_probability=np.full((2, 2), np.nan),
    )


def _edge_name(point: np.ndarray) -> str:
    x_m, y_m = point
    if y_m == pytest.approx(-0.5):
        return "bottom"
    if x_m == pytest.approx(0.5):
        return "right"
    if y_m == pytest.approx(0.5):
        return "top"
    if x_m == pytest.approx(-0.5):
        return "left"
    raise AssertionError(f"point {point!r} is not on a cell edge")


def _saddle_connections(graph: BoundaryGraph) -> set[frozenset[str]]:
    assert len(graph.arcs) == 2
    return {
        frozenset((_edge_name(arc.points_m[0]), _edge_name(arc.points_m[-1])))
        for arc in graph.arcs
    }


@pytest.mark.parametrize("complement", (False, True), ids=("case_5", "case_10"))
def test_asymptotic_decider_uses_positive_saddle_despite_negative_centre_average(
    complement: bool,
) -> None:
    # Shifted LL/LR/UR/UL values are +.2/-.05/+.2/-.5. Their centre average is
    # negative, but q_LL*q_UR - q_LR*q_UL is positive, so the positive phase connects.
    values = np.array((0.7, 0.45, 0.7, 0.0))
    if complement:
        values = 1.0 - values
    graph = trace_boundary_graph(_saddle_field(tuple(values)))

    assert _saddle_connections(graph) == {
        frozenset(("bottom", "right")),
        frozenset(("top", "left")),
    }


@pytest.mark.parametrize("complement", (False, True), ids=("case_5", "case_10"))
def test_asymptotic_decider_uses_negative_saddle_despite_positive_centre_average(
    complement: bool,
) -> None:
    # Shifted LL/LR/UR/UL values are +.05/-.2/+.5/-.2. Their centre average is
    # positive, but the bilinear saddle is negative, so the negative phase connects.
    values = np.array((0.55, 0.3, 1.0, 0.3))
    if complement:
        values = 1.0 - values
    graph = trace_boundary_graph(_saddle_field(tuple(values)))

    assert _saddle_connections(graph) == {
        frozenset(("bottom", "left")),
        frozenset(("right", "top")),
    }


def test_exact_bilinear_saddle_tie_is_deterministic_and_non_degenerate() -> None:
    field = _saddle_field((0.7, 0.3, 0.7, 0.3))

    first = trace_boundary_graph(field)
    second = trace_boundary_graph(field)

    assert _saddle_connections(first) == _saddle_connections(second)
    for first_arc, second_arc in zip(first.arcs, second.arcs, strict=True):
        np.testing.assert_array_equal(first_arc.points_m, second_arc.points_m)
        assert np.linalg.norm(first_arc.points_m[1] - first_arc.points_m[0]) > 0.0


def test_direct_support_splits_confirmed_and_hypothesized_arcs_at_frontier_vertices() -> None:
    coverage = np.zeros((16, 16), dtype=np.float64)
    coverage[5:11] = 3.0  # Repeated frames cannot publish a fraction above one.
    field = _analytic_field(
        lambda x, y: _linear_probability(x),
        direct_coverage=coverage,
    )

    graph = trace_boundary_graph(field)

    assert {"confirmed", "hypothesized"} <= {arc.status for arc in graph.arcs}
    assert any(vertex.kind == "frontier" for vertex in graph.vertices)
    assert graph.incomplete_reason == "frontiers_remaining"
    assert max(float(np.max(arc.direct_fraction)) for arc in graph.arcs) == pytest.approx(1.0)
    assert all(np.all((0.0 <= arc.direct_fraction) & (arc.direct_fraction <= 1.0)) for arc in graph.arcs)


def test_displaced_local_direct_contour_is_preserved_beside_flood_hypothesis() -> None:
    shape = (18, 18)
    x_m, _, _, _ = _coordinates(shape)
    direct_probability = np.full(shape, np.nan, dtype=np.float64)
    direct_probability[5:13] = _linear_probability(x_m[5:13] + 2.0)
    direct_coverage = np.where(np.isfinite(direct_probability), 1.0, 0.0)
    field = _analytic_field(
        lambda x, y: _linear_probability(x - 3.0),
        shape=shape,
        direct_coverage=direct_coverage,
        direct_probability=direct_probability,
    )

    graph = trace_boundary_graph(field)

    confirmed = [arc for arc in graph.arcs if arc.status == "confirmed"]
    hypotheses = [arc for arc in graph.arcs if arc.status == "hypothesized"]
    assert confirmed, "the finite direct x=-2 transition must become graph geometry"
    assert any(
        vertex.kind == "frontier" and vertex.position.x == pytest.approx(-2.0)
        for vertex in graph.vertices
    ), "the ends of the finite direct patch remain explicit frontier vertices"
    assert hypotheses, "the displaced global x=3 contour remains a separate hypothesis"
    np.testing.assert_allclose(
        np.concatenate([arc.points_m[:, 0] for arc in confirmed]),
        -2.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.concatenate([arc.points_m[:, 0] for arc in hypotheses]),
        3.0,
        atol=1e-12,
    )
    assert graph.complete is False


def test_direct_owned_uniform_cell_suppresses_conflicting_flood_crossing() -> None:
    shape = (2, 2)
    field = _analytic_field(
        lambda x, y: _linear_probability(x),
        shape=shape,
        direct_coverage=np.ones(shape),
        direct_probability=np.full(shape, 0.2),
    )

    graph = trace_boundary_graph(field)

    assert graph.arcs == ()
    assert graph.vertices == ()
    assert graph.complete is True


def test_one_cell_direct_segment_stays_confirmed_with_frontier_endpoints() -> None:
    shape = (4, 4)
    direct_probability = np.full(shape, np.nan)
    direct_probability[1:3, 1] = 0.2
    direct_probability[1:3, 2] = 0.8
    direct_coverage = np.where(np.isfinite(direct_probability), 1.0, 0.0)
    field = _analytic_field(
        lambda x, y: np.full_like(x, 0.2),
        shape=shape,
        direct_coverage=direct_coverage,
        direct_probability=direct_probability,
    )

    graph = trace_boundary_graph(field)

    assert len(graph.arcs) == 1
    arc = graph.arcs[0]
    assert arc.status == "confirmed"
    assert all(graph.vertices[vertex_id].kind == "frontier" for vertex_id in arc.vertex_ids)
    assert graph.complete is False
    assert graph.incomplete_reason == "frontiers_remaining"


def test_direct_bracket_without_owned_cell_breaks_a_flood_chain_at_a_frontier() -> None:
    shape = (6, 4)
    direct_probability = np.full(shape, np.nan)
    direct_probability[3, 1:3] = (0.2, 0.8)
    direct_coverage = np.where(np.isfinite(direct_probability), 1.0, 0.0)
    field = _analytic_field(
        lambda x, y: _linear_probability(x + 0.25),
        shape=shape,
        direct_coverage=direct_coverage,
        direct_probability=direct_probability,
    )

    graph = trace_boundary_graph(field)

    assert all(arc.status != "confirmed" for arc in graph.arcs)
    assert any(
        vertex.kind == "frontier"
        and vertex.position.x == pytest.approx(0.0)
        and vertex.position.y == pytest.approx(0.5)
        for vertex in graph.vertices
    )
    assert graph.incomplete_reason == "frontiers_remaining"


def test_shared_edge_uses_direct_crossing_location_without_promoting_flood_segment() -> None:
    shape = (6, 4)
    direct_probability = np.full(shape, np.nan)
    direct_probability[2:4, 1] = 0.2
    direct_probability[2:4, 2] = 0.8
    direct_coverage = np.where(np.isfinite(direct_probability), 1.0, 0.0)
    field = _analytic_field(
        lambda x, y: _linear_probability(x + 0.25),
        shape=shape,
        direct_coverage=direct_coverage,
        direct_probability=direct_probability,
    )

    graph = trace_boundary_graph(field)

    confirmed = [arc for arc in graph.arcs if arc.status == "confirmed"]
    hypotheses = [arc for arc in graph.arcs if arc.status == "hypothesized"]
    assert len(confirmed) == 1
    np.testing.assert_allclose(confirmed[0].points_m[:, 0], 0.0, atol=1e-12)
    assert hypotheses
    assert any(np.any(np.isclose(arc.points_m[:, 0], -0.25)) for arc in hypotheses)
    assert any(np.any(np.isclose(arc.points_m[:, 0], 0.0)) for arc in hypotheses)
    assert sum(vertex.kind == "frontier" for vertex in graph.vertices) == 2


def test_shared_edge_flood_annotations_use_the_published_direct_geometry_point() -> None:
    shape = (6, 4)
    x_m, _, _, _ = _coordinates(shape)
    direct_probability = np.full(shape, np.nan)
    direct_probability[2:4, 1] = 0.2
    direct_probability[2:4, 2] = 0.8
    direct_coverage = np.where(np.isfinite(direct_probability), 1.0, 0.0)
    sampling_confidence = np.where(x_m < 0.0, 0.08, 0.0)
    field = _analytic_field(
        lambda x, y: _linear_probability(x + 0.25),
        shape=shape,
        direct_coverage=direct_coverage,
        direct_probability=direct_probability,
        sampling_confidence=sampling_confidence,
    )
    field = replace(field, flood_support=2.0 + x_m)

    graph = trace_boundary_graph(field)

    shared_flood = [
        arc
        for arc in graph.arcs
        if arc.status != "confirmed"
        and np.any(np.isclose(arc.points_m[:, 0], 0.0))
        and np.any(np.isclose(arc.points_m[:, 0], -0.25))
    ]
    assert shared_flood
    assert all(arc.status == "frontier" for arc in shared_flood)
    for arc in shared_flood:
        shared = np.isclose(arc.points_m[:, 0], 0.0)
        np.testing.assert_allclose(arc.support[shared], 2.0, atol=1e-12)


def test_isolated_direct_bracket_is_retained_as_an_incomplete_frontier_vertex() -> None:
    shape = (4, 4)
    direct_probability = np.full(shape, np.nan)
    direct_probability[1, 1:3] = (0.2, 0.8)
    direct_coverage = np.where(np.isfinite(direct_probability), 1.0, 0.0)
    field = _analytic_field(
        lambda x, y: np.full_like(x, 0.2),
        shape=shape,
        direct_coverage=direct_coverage,
        direct_probability=direct_probability,
    )

    graph = trace_boundary_graph(field)

    assert graph.arcs == ()
    assert len(graph.vertices) == 1
    assert graph.vertices[0].kind == "frontier"
    assert graph.complete is False
    assert graph.incomplete_reason == "frontiers_remaining"


def test_threshold_node_keeps_each_direct_segments_actual_bracket_provenance() -> None:
    shape = (4, 4)
    direct_probability = np.full(shape, 0.2)
    direct_probability[1, 1] = 0.5
    direct_probability[1, 2] = 0.8
    direct_coverage = np.ones(shape)
    direct_coverage[2, 1] = 0.1
    field = _analytic_field(
        lambda x, y: direct_probability,
        shape=shape,
        direct_coverage=direct_coverage,
        direct_probability=direct_probability,
    )

    graph = trace_boundary_graph(field)

    assert not any(
        arc.status == "confirmed" and np.array_equal(arc.points_m[0], arc.points_m[-1])
        for arc in graph.arcs
    )
    affected = [
        arc
        for arc in graph.arcs
        if arc.status == "frontier" and np.any(np.isclose(arc.direct_fraction, 0.1))
    ]
    assert affected
    assert any(vertex.kind == "frontier" for vertex in graph.vertices)
    assert graph.complete is False
    assert graph.incomplete_reason == "frontiers_remaining"

    _, segments, _ = spatial_boundary._hybrid_marching_segments(field, 0.5)
    target = next(segment for segment in segments if segment.owner_cell == (1, 1))
    assert {target.first_seed.grid_edge, target.second_seed.grid_edge} == {
        ("v", 1, 1),
        ("v", 1, 2),
    }


def test_unconsumed_direct_edge_at_connected_threshold_node_remains_a_frontier() -> None:
    shape = (5, 5)
    direct_probability = np.full(shape, np.nan)
    direct_probability[1:4, 1:4] = 0.2
    direct_probability[2, 2] = 0.8
    direct_probability[1, 2] = 0.5
    direct_probability[0, 2] = 0.2
    direct_coverage = np.isfinite(direct_probability).astype(np.float64)
    field = _analytic_field(
        lambda x, y: np.full_like(x, 0.2),
        shape=shape,
        direct_coverage=direct_coverage,
        direct_probability=direct_probability,
    )

    graph = trace_boundary_graph(field)

    assert any(
        vertex.kind == "frontier"
        and vertex.position.x == pytest.approx(0.0)
        and vertex.position.y == pytest.approx(-1.0)
        for vertex in graph.vertices
    )
    assert graph.complete is False
    assert graph.incomplete_reason == "frontiers_remaining"

    _, segments, unconsumed = spatial_boundary._hybrid_marching_segments(field, 0.5)
    consumed_edges = {
        seed.grid_edge
        for segment in segments
        if segment.source == "direct"
        for seed in (segment.first_seed, segment.second_seed)
    }
    assert ("v", 0, 2) not in consumed_edges
    assert set(unconsumed) == {("v", 0, 2)}


def test_zero_length_threshold_node_pairs_selected_by_direct_cells_are_accounted() -> None:
    shape = (40, 40)
    mask = _circle_mask(shape, radius_m=17.5)
    angle_rad = math.radians(45.0)
    field = _analytic_field(
        lambda x, y: _finite_tooth_probability(x, y, angle_rad),
        shape=shape,
        domain_mask=mask,
    )

    _, segments, unconsumed = spatial_boundary._hybrid_marching_segments(field, 0.5)

    assert segments
    assert unconsumed == {}


@pytest.mark.parametrize("same_class_probability", (0.2, 0.8))
def test_same_class_direct_coverage_does_not_confirm_a_transition(
    same_class_probability: float,
) -> None:
    field = _analytic_field(
        lambda x, y: _linear_probability(x),
        direct_coverage=np.ones((16, 16)),
        direct_probability=np.full((16, 16), same_class_probability),
    )

    graph = trace_boundary_graph(field)

    assert graph.arcs == ()


def test_low_sampling_confidence_is_an_explicit_frontier() -> None:
    confidence = np.ones((16, 16), dtype=np.float64)
    confidence[7:9] = 0.0
    field = _analytic_field(
        lambda x, y: _linear_probability(x),
        sampling_confidence=confidence,
    )

    graph = trace_boundary_graph(
        field,
        BoundaryGraphConfig(minimum_sampling_confidence=0.5),
    )

    assert any(arc.status == "frontier" for arc in graph.arcs)
    assert graph.complete is False
    assert graph.incomplete_reason == "frontiers_remaining"


def test_contour_reaching_circular_mask_is_domain_truncated() -> None:
    mask = _circle_mask((24, 24), radius_m=9.5)
    graph = trace_boundary_graph(
        _analytic_field(lambda x, y: _linear_probability(x), shape=(24, 24), domain_mask=mask)
    )

    assert any(arc.status == "domain_truncated" for arc in graph.arcs)
    assert any(vertex.kind == "domain_truncated" for vertex in graph.vertices)
    assert graph.complete is True
    assert graph.incomplete_reason is None


def test_closed_loop_repeats_one_canonical_vertex_and_is_complete() -> None:
    field = _analytic_field(
        lambda x, y: _linear_probability(3.25 - np.hypot(x, y)),
        shape=(20, 20),
    )

    graph = trace_boundary_graph(field)

    assert graph.complete is True
    assert graph.incomplete_reason is None
    assert len(graph.arcs) == 1
    arc = graph.arcs[0]
    assert arc.status == "confirmed"
    assert arc.vertex_ids[0] == arc.vertex_ids[-1]
    np.testing.assert_array_equal(arc.points_m[0], arc.points_m[-1])
    canonical = min(map(tuple, arc.points_m[:-1]))
    assert tuple(arc.points_m[0]) == canonical


def test_unresolved_levels_return_empty_incomplete_graph_with_retained_digest() -> None:
    shape = (8, 8)
    unresolved = SpatialMetalPosterior(
        origin_x_m=-4.0,
        origin_y_m=-4.0,
        cell_size_m=1.0,
        domain_mask=np.ones(shape, dtype=bool),
        posterior_mean=None,
        flood_support=np.zeros(shape),
        sampling_confidence=np.zeros(shape),
        classification_confidence=np.zeros(shape),
        direct_coverage=np.zeros(shape),
        direct_metal_probability=None,
        direct_boundary_strength=None,
        direct_orientation_tensor=None,
        levels=None,
        length_scale_m=2.0,
        prior_precision=0.1,
        input_count=0,
        exclusions=(),
        input_digest=_DIGEST,
    )

    graph = trace_boundary_graph(unresolved, BoundaryGraphConfig(threshold=0.4))

    assert graph.vertices == ()
    assert graph.arcs == ()
    assert graph.input_digest == unresolved.input_digest
    assert graph.threshold == 0.4
    assert graph.complete is False
    assert graph.incomplete_reason == "levels_unresolved"


def test_contour_empty_graph_retains_the_configured_threshold() -> None:
    field = _analytic_field(lambda x, y: np.full_like(x, 0.25))

    graph = trace_boundary_graph(field, BoundaryGraphConfig(threshold=0.7))

    assert graph.arcs == ()
    assert graph.threshold == 0.7
    assert graph.complete is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 0.0},
        {"threshold": 1.0},
        {"threshold": float("nan")},
        {"minimum_sampling_confidence": -0.1},
        {"minimum_sampling_confidence": 1.1},
        {"minimum_direct_fraction": -0.1},
        {"minimum_direct_fraction": 1.1},
    ],
)
def test_malformed_graph_config_is_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        BoundaryGraphConfig(**kwargs)


def test_malformed_evidence_shapes_are_rejected() -> None:
    field = _analytic_field(lambda x, y: _linear_probability(x))
    malformed = replace(field, posterior_mean=np.zeros((2, 2)))

    with pytest.raises(ValueError, match="posterior_mean"):
        trace_boundary_graph(malformed)


def test_non_boolean_domain_mask_is_rejected_even_if_shape_matches() -> None:
    field = _analytic_field(lambda x, y: _linear_probability(x))
    object.__setattr__(field, "domain_mask", np.ones((16, 16), dtype=np.float64))

    with pytest.raises(ValueError, match="domain_mask"):
        trace_boundary_graph(field)


def _assert_byte_backed_immutable(values: np.ndarray) -> None:
    with pytest.raises(ValueError):
        values.flat[0] = 0.0
    with pytest.raises(ValueError):
        values.setflags(write=True)


def test_arc_arrays_are_independently_owned_byte_backed_and_immutable() -> None:
    source = {
        "points_m": np.array([[0.0, 0.0], [0.0, -1.0]]),
        "tangents": np.array([[0.0, -1.0], [0.0, -1.0]]),
        "vacuum_to_metal_normals": np.array([[1.0, 0.0], [1.0, 0.0]]),
        "support": np.array([2.0, 2.0]),
        "direct_fraction": np.array([1.0, 1.0]),
    }
    arc = BoundaryArc(vertex_ids=(0, 1), status="confirmed", **source)
    for values in source.values():
        values[...] = 19.0

    np.testing.assert_array_equal(arc.points_m, [[0.0, 0.0], [0.0, -1.0]])
    arrays = (
        arc.points_m,
        arc.tangents,
        arc.vacuum_to_metal_normals,
        arc.support,
        arc.direct_fraction,
    )
    for values in arrays:
        _assert_byte_backed_immutable(values)
    for index, first in enumerate(arrays):
        for second in arrays[index + 1 :]:
            assert not np.shares_memory(first, second)


def test_open_arc_rejects_tangents_and_metal_side_opposed_to_traversal() -> None:
    with pytest.raises(ValueError, match="traversal"):
        BoundaryArc(
            vertex_ids=(0, 1),
            points_m=np.array([[0.0, 0.0], [0.0, 1.0]]),
            tangents=np.array([[0.0, -1.0], [0.0, -1.0]]),
            vacuum_to_metal_normals=np.array([[1.0, 0.0], [1.0, 0.0]]),
            support=np.array([2.0, 2.0]),
            direct_fraction=np.array([1.0, 1.0]),
            status="confirmed",
        )


def _closed_square_arc_fields() -> dict[str, np.ndarray]:
    return {
        "points_m": np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]
        ),
        "tangents": np.array(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]]
        ),
        "vacuum_to_metal_normals": np.array(
            [[0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]]
        ),
        "support": np.array([1.0, 2.0, 3.0, 4.0, 1.0]),
        "direct_fraction": np.array([0.1, 0.2, 0.3, 0.4, 0.1]),
    }


def test_closed_arc_rejects_locally_reversed_traversal() -> None:
    fields = _closed_square_arc_fields()
    fields["tangents"] *= -1.0
    fields["vacuum_to_metal_normals"] *= -1.0

    with pytest.raises(ValueError, match="traversal"):
        BoundaryArc(vertex_ids=(0, 0), status="confirmed", **fields)


def test_open_arc_rejects_a_bad_start_hidden_by_terminal_field_averaging() -> None:
    vertical = math.sqrt(0.96)

    with pytest.raises(ValueError, match="traversal"):
        BoundaryArc(
            vertex_ids=(0, 1),
            points_m=np.array([[0.0, 0.0], [1.0, 0.0]]),
            tangents=np.array([[-0.2, vertical], [1.0, 0.0]]),
            vacuum_to_metal_normals=np.array([[-vertical, -0.2], [0.0, 1.0]]),
            support=np.ones(2),
            direct_fraction=np.ones(2),
            status="confirmed",
        )


def test_closed_arc_requires_matching_tangent_and_normal_seam_fields() -> None:
    fields = _closed_square_arc_fields()
    fields["tangents"][-1] = (0.0, 1.0)
    fields["vacuum_to_metal_normals"][-1] = (-1.0, 0.0)

    with pytest.raises(ValueError, match="seam"):
        BoundaryArc(vertex_ids=(0, 0), status="confirmed", **fields)


@pytest.mark.parametrize(
    ("field_name", "last_value"),
    (("support", 2.0), ("direct_fraction", 0.9)),
)
def test_closed_arc_requires_matching_scalar_seam_fields(
    field_name: str,
    last_value: float,
) -> None:
    fields = _closed_square_arc_fields()
    fields[field_name][-1] = last_value

    with pytest.raises(ValueError, match="seam"):
        BoundaryArc(vertex_ids=(0, 0), status="confirmed", **fields)


def test_high_curvature_analytic_contours_keep_cell_directed_traversal() -> None:
    coefficients = np.array(
        [
            [0.10021488993141882, -0.5601098671682582, -1.0312979681269934,
             0.4765285113330109, -0.8532503175609265],
            [-0.3582919723298022, -0.0892000537049489, 0.385104174182408,
             0.46116198661092983, 0.054223542827762254],
            [-1.9313076540480802, -0.20659269834007993, -0.7755394099071095,
             -0.11134755206603067, 0.9913261626706856],
            [0.8048242912748194, 0.22033026805532738, 0.5057597974126101,
             -1.4884082007347101, 0.19486746569227698],
            [0.6245107789489606, -0.7061272860867858, 0.40498760190911653,
             -0.3808262513090348, 1.000506751356722],
        ]
    )

    def probability(x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        signed = np.zeros_like(x_m)
        for index, row in enumerate(coefficients, start=1):
            signed += row[0] * np.sin(index * x_m / 15.0 + row[1])
            signed += row[2] * np.cos(index * y_m / 17.0 + row[3])
            signed += row[4] * np.sin(index * (x_m + y_m) / 23.0)
        return 1.0 / (1.0 + np.exp(-signed))

    graph = trace_boundary_graph(_analytic_field(probability, shape=(40, 40)))

    assert graph.arcs
    assert all(vertex.kind != "ambiguous" for vertex in graph.vertices)
    for arc in graph.arcs:
        if np.array_equal(arc.points_m[0], arc.points_m[-1]):
            continue
        displacements = np.diff(arc.points_m, axis=0)
        mean_tangents = arc.tangents[:-1] + arc.tangents[1:]
        traversal_left = np.column_stack((-displacements[:, 1], displacements[:, 0]))
        mean_normals = arc.vacuum_to_metal_normals[:-1] + arc.vacuum_to_metal_normals[1:]
        assert np.all(np.sum(displacements * mean_tangents, axis=1) > 0.0)
        assert np.all(np.sum(traversal_left * mean_normals, axis=1) > 0.0)


def _valid_graph_objects() -> tuple[BoundaryVertex, BoundaryVertex, BoundaryArc, BoundaryGraph]:
    first = BoundaryVertex(
        position=StagePosition(x=0.0, y=0.0),
        position_sigma_m=0.5,
        kind="ordinary",
        evidence_ids=(),
    )
    second = BoundaryVertex(
        position=StagePosition(x=0.0, y=-1.0),
        position_sigma_m=0.5,
        kind="ordinary",
        evidence_ids=(),
    )
    arc = BoundaryArc(
        vertex_ids=(0, 1),
        points_m=np.array([[0.0, 0.0], [0.0, -1.0]]),
        tangents=np.array([[0.0, -1.0], [0.0, -1.0]]),
        vacuum_to_metal_normals=np.array([[1.0, 0.0], [1.0, 0.0]]),
        support=np.array([2.0, 2.0]),
        direct_fraction=np.array([1.0, 1.0]),
        status="confirmed",
    )
    graph = BoundaryGraph(
        vertices=(first, second),
        arcs=(arc,),
        input_digest=_DIGEST,
        config_digest="2" * 64,
        threshold=0.5,
        complete=True,
        incomplete_reason=None,
    )
    return first, second, arc, graph


def test_graph_validates_vertex_indices_endpoint_positions_and_digest() -> None:
    first, second, arc, graph = _valid_graph_objects()
    assert graph.arcs[0].vertex_ids == (0, 1)

    with pytest.raises(ValueError, match="vertex"):
        replace(graph, arcs=(replace(arc, vertex_ids=(0, 2)),))
    moved = replace(
        second,
        position=StagePosition(x=0.25, y=-1.0),
    )
    with pytest.raises(ValueError, match="endpoint"):
        replace(graph, vertices=(first, moved))
    with pytest.raises(ValueError, match="digest"):
        replace(graph, config_digest="not-a-digest")
    with pytest.raises(ValueError, match="threshold"):
        replace(graph, threshold=1.0)


@pytest.mark.parametrize(
    "position",
    [
        StagePosition(x=float("inf"), y=0.0),
        StagePosition(x=0.0, y=0.0, z=0.0),
    ],
)
def test_boundary_vertices_require_finite_xy_and_all_other_axes_unset(
    position: StagePosition,
) -> None:
    with pytest.raises(ValueError):
        BoundaryVertex(
            position=position,
            position_sigma_m=0.5,
            kind="ordinary",
            evidence_ids=(),
        )


def test_result_digests_are_deterministic_sensitive_and_retain_input_provenance() -> None:
    field = _analytic_field(lambda x, y: _linear_probability(x), input_digest="a" * 64)

    default_first = trace_boundary_graph(field)
    default_second = trace_boundary_graph(field)
    changed = trace_boundary_graph(
        field,
        BoundaryGraphConfig(minimum_direct_fraction=0.75),
    )
    shifted_threshold = trace_boundary_graph(field, BoundaryGraphConfig(threshold=0.625))

    assert default_first.input_digest == field.input_digest
    assert default_second.input_digest == field.input_digest
    assert default_first.config_digest == default_second.config_digest
    assert default_first.config_digest != changed.config_digest
    assert default_first.threshold == 0.5
    assert shifted_threshold.threshold == 0.625
    assert default_first.config_digest != shifted_threshold.config_digest
    assert len(default_first.config_digest) == 64
    assert set(default_first.config_digest) <= set("0123456789abcdef")


def _finite_tooth_probability(
    x_m: np.ndarray,
    y_m: np.ndarray,
    angle_rad: float,
) -> np.ndarray:
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    along = cosine * x_m + sine * y_m
    outward = -sine * x_m + cosine * y_m
    body = -outward
    tooth = np.minimum.reduce(
        (
            3.25 - np.abs(along),
            outward,
            5.25 - outward,
        )
    )
    return np.clip(0.5 + np.maximum(body, tooth) / 1.5, 0.0, 1.0)


def _inverse_rotate(points: np.ndarray, angle_rad: float) -> np.ndarray:
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    inverse = np.array([[cosine, sine], [-sine, cosine]])
    return points @ inverse.T


def _hausdorff(first: np.ndarray, second: np.ndarray) -> float:
    distances = np.linalg.norm(first[:, None, :] - second[None, :, :], axis=2)
    return float(max(np.max(np.min(distances, axis=1)), np.max(np.min(distances, axis=0))))


@pytest.mark.parametrize("angle_deg", (0.0, 13.0, 45.0, 87.0))
def test_finite_tooth_graph_is_analytically_rotation_covariant(angle_deg: float) -> None:
    shape = (40, 40)
    mask = _circle_mask(shape, radius_m=17.5)
    reference = trace_boundary_graph(
        _analytic_field(
            lambda x, y: _finite_tooth_probability(x, y, 0.0),
            shape=shape,
            domain_mask=mask,
        )
    )
    angle_rad = math.radians(angle_deg)
    rotated = trace_boundary_graph(
        _analytic_field(
            lambda x, y: _finite_tooth_probability(x, y, angle_rad),
            shape=shape,
            domain_mask=mask,
        )
    )

    assert _component_count(reference) == _component_count(rotated) == 1
    assert {arc.status for arc in reference.arcs} == {arc.status for arc in rotated.arcs}
    error = _hausdorff(_all_points(reference), _inverse_rotate(_all_points(rotated), angle_rad))
    assert error <= 1.0 + 1e-12


def test_finite_tooth_topology_and_support_status_are_stable_at_every_integer_angle() -> None:
    shape = (40, 40)
    mask = _circle_mask(shape, radius_m=17.5)

    def graph_at(angle_deg: float) -> BoundaryGraph:
        angle_rad = math.radians(angle_deg)
        return trace_boundary_graph(
            _analytic_field(
                lambda x, y: _finite_tooth_probability(x, y, angle_rad),
                shape=shape,
                domain_mask=mask,
            )
        )

    reference = graph_at(0.0)
    reference_signature = (
        _component_count(reference),
        len(reference.vertices),
        len(reference.arcs),
        tuple(sorted(arc.status for arc in reference.arcs)),
        reference.complete,
        reference.incomplete_reason,
    )
    for angle_deg in range(1, 180):
        graph = graph_at(float(angle_deg))
        assert (
            _component_count(graph),
            len(graph.vertices),
            len(graph.arcs),
            tuple(sorted(arc.status for arc in graph.arcs)),
            graph.complete,
            graph.incomplete_reason,
        ) == reference_signature, f"topology/support changed at {angle_deg} degrees"


@pytest.mark.parametrize("angle_deg", (45.0, 135.0))
def test_finite_direct_overlay_keeps_topology_when_crossings_land_on_grid_nodes(
    angle_deg: float,
) -> None:
    shape = (64, 64)
    x_m, y_m, _, _ = _coordinates(shape)

    def graph_at(rotation_deg: float, translation_m: float) -> BoundaryGraph:
        angle_rad = math.radians(rotation_deg)
        cosine = math.cos(angle_rad)
        sine = math.sin(angle_rad)
        across = cosine * x_m + sine * y_m - translation_m
        along = -sine * x_m + cosine * y_m
        direct_mask = (np.abs(across) <= 3.5) & (np.abs(along) <= 10.5)
        direct_probability = np.where(direct_mask, _linear_probability(across), np.nan)
        return trace_boundary_graph(
            _analytic_field(
                lambda x, y: _linear_probability(
                    cosine * x + sine * y - translation_m - 8.0
                ),
                shape=shape,
                direct_coverage=direct_mask.astype(np.float64),
                direct_probability=direct_probability,
            )
        )

    def signature(graph: BoundaryGraph) -> tuple[object, ...]:
        return (
            _component_count(graph),
            len(graph.vertices),
            len(graph.arcs),
            tuple(sorted(arc.status for arc in graph.arcs)),
            graph.complete,
            graph.incomplete_reason,
        )

    reference = graph_at(0.0, 0.0)
    aligned = graph_at(angle_deg, 0.0)
    translated = graph_at(angle_deg, 0.13)

    assert signature(aligned) == signature(reference)
    assert signature(translated) == signature(reference)
    assert sum(arc.status == "confirmed" for arc in aligned.arcs) == 1


def test_public_signature_and_package_exports_do_not_accept_seating_geometry() -> None:
    assert tuple(inspect.signature(trace_boundary_graph).parameters) == ("evidence", "config")

    assert analysis.BoundaryArc is BoundaryArc
    assert analysis.BoundaryGraph is BoundaryGraph
    assert analysis.BoundaryGraphConfig is BoundaryGraphConfig
    assert analysis.BoundaryVertex is BoundaryVertex
    assert analysis.trace_boundary_graph is trace_boundary_graph


def test_boundary_module_import_is_independent_of_twin_profile_motion_and_qt() -> None:
    script = textwrap.dedent(
        """
        import builtins

        forbidden = (
            "autoacem.adapters",
            "autoacem.qtui",
            "autoacem.recipes",
            "autoacem.sim",
            "PySide6",
            "pyqtgraph",
        )
        original = builtins.__import__

        def guarded(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith(forbidden):
                raise AssertionError(f"forbidden import: {name}")
            return original(name, globals, locals, fromlist, level)

        builtins.__import__ = guarded
        from autoacem.analysis.spatial_boundary import trace_boundary_graph
        assert trace_boundary_graph is not None
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
