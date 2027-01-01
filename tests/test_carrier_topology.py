"""Adversarial contract tests for evidence-derived carrier topology.

The geometric dimensions in this file are test oracles.  They are never passed as a carrier
profile, nominal tooth width, seating angle, or Park position to the production interpreter.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import itertools
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from autoacem import analysis
from autoacem.analysis import CarrierLevels, estimate_levels
from autoacem.analysis.carrier_topology import (
    BoundaryCorner,
    BoundaryEvidenceGap,
    BoundaryTooth,
    CarrierBoundaryModel,
    CarrierTopologyConfig,
    MainEdgeFamily,
    interpret_carrier_topology,
)
from autoacem.analysis.spatial_boundary import (
    BoundaryArc,
    BoundaryGraph,
    BoundaryGraphConfig,
    BoundaryVertex,
    trace_boundary_graph,
)
from autoacem.analysis.spatial_flood import (
    SpatialFloodConfig,
    SpatialInferenceDomain,
    SpatialMetalPosterior,
    build_spatial_metal_posterior,
)
from autoacem.analysis.spatial_survey import SpatialSurveyFrame
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import Frame, StagePosition
from autoacem.recipes.find_carrier_edge import FindCarrierEdge
from autoacem.recipes.find_carrier_frame import FindCarrierFrame
from autoacem.recipes.map_carrier_edge import MapCarrierEdge
from autoacem.sim.edge_search import Scenario, run_rung
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_DIGEST = "a" * 64
_OTHER_DIGEST = "b" * 64
_CONFIG_DIGEST = "c" * 64
_DEFAULT_CELL_M = 2.0 * _UM
_DEFAULT_RADIUS_M = 60.0 * _UM
_DEFAULT_SHAPE = (64, 64)


@dataclass(frozen=True)
class _Route:
    points_m: np.ndarray
    status: str = "confirmed"
    direct_fraction: np.ndarray | float = 1.0
    support: np.ndarray | float = 1.0
    start_kind: str = "ordinary"
    end_kind: str = "ordinary"
    evidence_id: str = "analytic"


@dataclass(frozen=True)
class _AnalyticFixture:
    graph: BoundaryGraph
    evidence: SpatialMetalPosterior
    config: CarrierTopologyConfig
    local_contour_m: np.ndarray
    angle_rad: float
    translation_m: tuple[float, float]


def _rotation(angle_rad: float) -> np.ndarray:
    return np.array(
        (
            (math.cos(angle_rad), -math.sin(angle_rad)),
            (math.sin(angle_rad), math.cos(angle_rad)),
        ),
        dtype=np.float64,
    )


def _transform_points(
    points_m: np.ndarray,
    angle_rad: float,
    translation_m: tuple[float, float],
) -> np.ndarray:
    return np.asarray(points_m, dtype=np.float64) @ _rotation(angle_rad).T + np.asarray(
        translation_m,
        dtype=np.float64,
    )


def _inverse_points(
    points_m: np.ndarray,
    angle_rad: float,
    translation_m: tuple[float, float],
) -> np.ndarray:
    return (np.asarray(points_m, dtype=np.float64) - np.asarray(translation_m)) @ _rotation(
        angle_rad
    )


def _canonicalize_closed(
    points_m: np.ndarray,
    *parallel_values: np.ndarray,
) -> tuple[np.ndarray, ...]:
    points = np.asarray(points_m, dtype=np.float64)
    if not np.array_equal(points[0], points[-1]):
        return (points, *parallel_values)
    unique = points[:-1]
    canonical_index = min(range(len(unique)), key=lambda index: tuple(unique[index]))
    rolled_points = np.roll(unique, -canonical_index, axis=0)
    outputs: list[np.ndarray] = [np.vstack((rolled_points, rolled_points[0]))]
    for values in parallel_values:
        array = np.asarray(values)
        unique_values = array[:-1]
        rolled = np.roll(unique_values, -canonical_index, axis=0)
        outputs.append(np.concatenate((rolled, rolled[:1]), axis=0))
    return tuple(outputs)


def _expanded_point_values(values: np.ndarray | float, count: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        return np.full(count, float(array), dtype=np.float64)
    if array.shape != (count,):
        raise ValueError(f"point values must have shape ({count},)")
    return array.copy()


def _directed_arc(route: _Route, vertex_ids: tuple[int, int]) -> BoundaryArc:
    points = np.asarray(route.points_m, dtype=np.float64)
    direct_fraction = _expanded_point_values(route.direct_fraction, len(points))
    support = _expanded_point_values(route.support, len(points))
    if np.array_equal(points[0], points[-1]):
        points, direct_fraction, support = _canonicalize_closed(
            points,
            direct_fraction,
            support,
        )
    displacements = np.diff(points, axis=0)
    segment_tangents = displacements / np.linalg.norm(displacements, axis=1)[:, None]
    if np.array_equal(points[0], points[-1]):
        tangents = np.vstack((segment_tangents, segment_tangents[0]))
    else:
        tangents = np.vstack((segment_tangents, segment_tangents[-1]))
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    return BoundaryArc(
        vertex_ids=vertex_ids,
        points_m=points,
        tangents=tangents,
        vacuum_to_metal_normals=normals,
        support=support,
        direct_fraction=direct_fraction,
        status=route.status,
    )


def _make_graph(
    routes: Sequence[_Route],
    *,
    input_digest: str = _DIGEST,
    threshold: float = 0.5,
    complete: bool | None = None,
) -> BoundaryGraph:
    kind_priority = {
        "ordinary": 0,
        "corner": 1,
        "frontier": 2,
        "domain_truncated": 3,
        "ambiguous": 4,
    }
    positions: dict[tuple[float, float], np.ndarray] = {}
    kinds: dict[tuple[float, float], str] = {}
    evidence_ids: dict[tuple[float, float], set[str]] = {}
    endpoint_keys: list[tuple[tuple[float, float], tuple[float, float]]] = []
    normalized_routes: list[_Route] = []
    for route in routes:
        points = np.asarray(route.points_m, dtype=np.float64)
        direct = _expanded_point_values(route.direct_fraction, len(points))
        support = _expanded_point_values(route.support, len(points))
        if np.array_equal(points[0], points[-1]):
            points, direct, support = _canonicalize_closed(points, direct, support)
        normalized = replace(
            route,
            points_m=points,
            direct_fraction=direct,
            support=support,
        )
        normalized_routes.append(normalized)
        first_key = tuple(float(value) for value in points[0])
        last_key = tuple(float(value) for value in points[-1])
        endpoint_keys.append((first_key, last_key))
        for key, kind in ((first_key, route.start_kind), (last_key, route.end_kind)):
            positions[key] = np.asarray(key, dtype=np.float64)
            current = kinds.get(key, "ordinary")
            if kind_priority[kind] > kind_priority[current]:
                kinds[key] = kind
            else:
                kinds.setdefault(key, current)
            evidence_ids.setdefault(key, set()).add(route.evidence_id)

    ordered_keys = tuple(positions)
    vertex_index = {key: index for index, key in enumerate(ordered_keys)}
    vertices = tuple(
        BoundaryVertex(
            position=StagePosition(x=positions[key][0], y=positions[key][1]),
            position_sigma_m=0.25 * _DEFAULT_CELL_M,
            kind=kinds[key],
            evidence_ids=tuple(sorted(evidence_ids[key])),
        )
        for key in ordered_keys
    )
    arcs = tuple(
        _directed_arc(
            route,
            (vertex_index[first_key], vertex_index[last_key]),
        )
        for route, (first_key, last_key) in zip(
            normalized_routes,
            endpoint_keys,
            strict=True,
        )
    )
    if complete is None:
        complete = all(route.status == "confirmed" for route in routes) and all(
            kinds[key] == "ordinary" for key in ordered_keys
        )
    return BoundaryGraph(
        vertices=vertices,
        arcs=arcs,
        input_digest=input_digest,
        config_digest=_CONFIG_DIGEST,
        threshold=threshold,
        complete=complete,
        incomplete_reason=None if complete else "analytic_partial",
    )


def _grid_coordinates(
    *,
    shape: tuple[int, int],
    cell_size_m: float,
    translation_m: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    rows, columns = shape
    origin_x_m = translation_m[0] - 0.5 * columns * cell_size_m
    origin_y_m = translation_m[1] - 0.5 * rows * cell_size_m
    x_m = origin_x_m + (np.arange(columns) + 0.5) * cell_size_m
    y_m = origin_y_m + (np.arange(rows) + 0.5) * cell_size_m
    return np.meshgrid(x_m, y_m)[0], np.meshgrid(x_m, y_m)[1], origin_x_m, origin_y_m


def _inside_polygon(x_m: np.ndarray, y_m: np.ndarray, polygon_m: np.ndarray) -> np.ndarray:
    polygon = np.asarray(polygon_m, dtype=np.float64)
    if np.array_equal(polygon[0], polygon[-1]):
        polygon = polygon[:-1]
    inside = np.zeros(np.shape(x_m), dtype=bool)
    previous = polygon[-1]
    for current in polygon:
        x0, y0 = previous
        x1, y1 = current
        crosses = (y0 > y_m) != (y1 > y_m)
        denominator = y1 - y0
        safe_denominator = denominator if abs(denominator) > 1e-30 else 1e-30
        crossing_x = x0 + (y_m - y0) * (x1 - x0) / safe_denominator
        inside ^= crosses & (x_m < crossing_x)
        previous = current
    return inside


def _phase_for_contour(
    local_x_m: np.ndarray,
    local_y_m: np.ndarray,
    contour_m: np.ndarray,
    *,
    include_hole: bool,
    include_island: bool,
) -> np.ndarray:
    phase = _inside_polygon(local_x_m, local_y_m, contour_m)
    if include_hole:
        hole = ((local_x_m + 13.0 * _UM) / (5.0 * _UM)) ** 2 + (
            (local_y_m - 16.0 * _UM) / (4.0 * _UM)
        ) ** 2 <= 1.0
        phase &= ~hole
    if include_island:
        island = ((local_x_m - 47.0 * _UM) / (4.0 * _UM)) ** 2 + (
            (local_y_m + 15.0 * _UM) / (5.0 * _UM)
        ) ** 2 <= 1.0
        phase |= island
    return phase


def _make_evidence(
    contour_m: np.ndarray,
    *,
    angle_rad: float = 0.0,
    translation_m: tuple[float, float] = (0.0, 0.0),
    cell_size_m: float = _DEFAULT_CELL_M,
    shape: tuple[int, int] = _DEFAULT_SHAPE,
    radius_m: float = _DEFAULT_RADIUS_M,
    input_digest: str = _DIGEST,
    include_hole: bool = False,
    include_island: bool = False,
    direct_coverage: np.ndarray | None = None,
    direct_probability: np.ndarray | None | object = ...,
    posterior_probability: np.ndarray | None | object = ...,
    resolved: bool = True,
) -> SpatialMetalPosterior:
    x_m, y_m, origin_x_m, origin_y_m = _grid_coordinates(
        shape=shape,
        cell_size_m=cell_size_m,
        translation_m=translation_m,
    )
    centered = np.column_stack(((x_m - translation_m[0]).ravel(), (y_m - translation_m[1]).ravel()))
    local = centered @ _rotation(angle_rad)
    local_x_m = local[:, 0].reshape(shape)
    local_y_m = local[:, 1].reshape(shape)
    domain_mask = np.hypot(x_m - translation_m[0], y_m - translation_m[1]) <= radius_m
    phase = _phase_for_contour(
        local_x_m,
        local_y_m,
        contour_m,
        include_hole=include_hole,
        include_island=include_island,
    )
    probability = np.where(phase, 0.9, 0.1)
    probability = np.where(domain_mask, probability, np.nan)
    if direct_coverage is None:
        direct_coverage = domain_mask.astype(np.float64)
    else:
        direct_coverage = np.where(domain_mask, direct_coverage, 0.0)
    if not resolved:
        posterior: np.ndarray | None = None
        direct: np.ndarray | None = None
    else:
        posterior = probability if posterior_probability is ... else posterior_probability
        if posterior is not None:
            posterior = np.where(domain_mask, posterior, np.nan)
        direct = probability if direct_probability is ... else direct_probability
        if direct is not None:
            direct = np.where(domain_mask & (direct_coverage > 0.0), direct, np.nan)
    zeros = np.zeros(shape, dtype=np.float64)
    boundary_strength = np.where(domain_mask, zeros, np.nan) if resolved else None
    orientation = np.full((*shape, 2, 2), np.nan, dtype=np.float64) if resolved else None
    if orientation is not None:
        orientation[domain_mask] = 0.0
    return SpatialMetalPosterior(
        origin_x_m=origin_x_m,
        origin_y_m=origin_y_m,
        cell_size_m=cell_size_m,
        domain_mask=domain_mask,
        posterior_mean=posterior,
        flood_support=np.where(domain_mask, 2.0 if resolved else 0.0, 0.0),
        sampling_confidence=np.where(domain_mask, 1.0 if resolved else 0.0, 0.0),
        classification_confidence=np.where(domain_mask, 0.8 if resolved else 0.0, 0.0),
        direct_coverage=direct_coverage,
        direct_metal_probability=direct,
        direct_boundary_strength=boundary_strength,
        direct_orientation_tensor=orientation,
        levels=CarrierLevels(vacuum=0.0, bulk=1.0) if resolved else None,
        length_scale_m=2.0 * cell_size_m,
        prior_precision=0.1,
        input_count=1 if resolved else 0,
        exclusions=(),
        input_digest=input_digest,
    )


def _three_tooth_contour_m() -> np.ndarray:
    return _UM * np.array(
        (
            (-36.0, 0.0),
            (-28.0, 0.0),
            (-26.0, -7.0),
            (-24.0, -7.0),
            (-22.0, 0.0),
            (-14.0, 0.0),
            (-12.0, -11.0),
            (-7.0, -11.0),
            (-5.0, 0.0),
            (5.0, 0.0),
            (8.0, -8.0),
            (10.0, -9.0),
            (12.0, -9.5),
            (14.0, -9.0),
            (16.0, -8.0),
            (17.0, 0.0),
            (36.0, 0.0),
            (36.0, 12.0),
            (31.0, 21.0),
            (21.0, 28.0),
            (8.0, 31.0),
            (-6.0, 30.0),
            (-20.0, 27.0),
            (-31.0, 20.0),
            (-36.0, 10.0),
            (-36.0, 0.0),
        ),
        dtype=np.float64,
    )


def _two_tooth_irregular_contour_m() -> np.ndarray:
    return _UM * np.array(
        (
            (-36.0, 0.0),
            (-26.0, 0.0),
            (-24.0, -6.0),
            (-20.0, -6.0),
            (-18.0, 0.0),
            (8.0, 0.0),
            (11.0, -10.0),
            (18.0, -10.0),
            (21.0, 0.0),
            (36.0, 0.0),
            (36.0, 12.0),
            (25.0, 27.0),
            (2.0, 31.0),
            (-23.0, 27.0),
            (-36.0, 12.0),
            (-36.0, 0.0),
        ),
        dtype=np.float64,
    )


def _default_config(cell_size_m: float = _DEFAULT_CELL_M) -> CarrierTopologyConfig:
    return CarrierTopologyConfig(
        corner_scales_m=(2.0 * cell_size_m, 3.0 * cell_size_m, 4.0 * cell_size_m),
        line_offset_tolerance_m=1.5 * cell_size_m,
        minimum_corner_turn_rad=math.radians(35.0),
        line_angle_tolerance_rad=math.radians(12.0),
        minimum_confirmed_fraction=0.6,
    )


def _analytic_fixture(
    *,
    contour_m: np.ndarray | None = None,
    angle_rad: float = 0.0,
    translation_m: tuple[float, float] = (0.0, 0.0),
    cell_size_m: float = _DEFAULT_CELL_M,
    shape: tuple[int, int] = _DEFAULT_SHAPE,
    include_hole: bool = True,
    include_island: bool = True,
    direct_fraction: np.ndarray | float = 1.0,
) -> _AnalyticFixture:
    local_contour = _three_tooth_contour_m() if contour_m is None else contour_m
    transformed = _transform_points(local_contour, angle_rad, translation_m)
    routes = [_Route(transformed, direct_fraction=direct_fraction, evidence_id="carrier-body")]
    if include_hole:
        routes.append(
            _Route(
                _transform_points(
                    _ellipse_contour_m((-13.0, 16.0), (5.0, 4.0), clockwise=True),
                    angle_rad,
                    translation_m,
                ),
                evidence_id="enclosed-hole",
            )
        )
    if include_island:
        routes.append(
            _Route(
                _transform_points(
                    _ellipse_contour_m((47.0, -15.0), (4.0, 5.0), clockwise=False),
                    angle_rad,
                    translation_m,
                ),
                evidence_id="disconnected-island",
            )
        )
    graph = _make_graph(tuple(routes))
    evidence = _make_evidence(
        local_contour,
        angle_rad=angle_rad,
        translation_m=translation_m,
        cell_size_m=cell_size_m,
        shape=shape,
        include_hole=include_hole,
        include_island=include_island,
    )
    return _AnalyticFixture(
        graph=graph,
        evidence=evidence,
        config=_default_config(cell_size_m),
        local_contour_m=local_contour,
        angle_rad=angle_rad,
        translation_m=translation_m,
    )


def _model_fingerprint(model: CarrierBoundaryModel) -> tuple[object, ...]:
    main = None
    if model.main_edge is not None:
        main = dataclasses.astuple(model.main_edge)
    corners = tuple(dataclasses.astuple(corner) for corner in model.corners)
    teeth = tuple(
        (
            tooth.departure_root,
            tooth.return_root,
            tooth.tip_points_m.tobytes(),
            tooth.departure_flank_points_m.tobytes(),
            tooth.return_flank_points_m.tobytes(),
            tooth.width_m,
            tooth.height_m,
            tooth.confidence,
        )
        for tooth in model.teeth
    )
    evidence_gaps = tuple(dataclasses.astuple(gap) for gap in model.evidence_gaps)
    return (
        main,
        corners,
        teeth,
        evidence_gaps,
        model.ambiguous_arc_indices,
        model.analysis_digest,
        model.complete,
    )


def _array_fingerprint(values: np.ndarray | None) -> tuple[object, ...] | None:
    if values is None:
        return None
    return (values.dtype.str, values.shape, values.tobytes(), values.flags.writeable)


def _input_fingerprint(
    graph: BoundaryGraph,
    evidence: SpatialMetalPosterior,
) -> tuple[object, ...]:
    graph_arrays = tuple(
        tuple(
            _array_fingerprint(values)
            for values in (
                arc.points_m,
                arc.tangents,
                arc.vacuum_to_metal_normals,
                arc.support,
                arc.direct_fraction,
            )
        )
        for arc in graph.arcs
    )
    evidence_arrays = tuple(
        _array_fingerprint(getattr(evidence, name))
        for name in (
            "domain_mask",
            "posterior_mean",
            "flood_support",
            "sampling_confidence",
            "classification_confidence",
            "direct_coverage",
            "direct_metal_probability",
            "direct_boundary_strength",
            "direct_orientation_tensor",
        )
    )
    return graph_arrays, evidence_arrays


def _tooth_local_geometry(
    model: CarrierBoundaryModel,
    *,
    angle_rad: float,
    translation_m: tuple[float, float],
) -> tuple[tuple[object, ...], ...]:
    records: list[tuple[object, ...]] = []
    for tooth in model.teeth:
        departure = _inverse_points(
            np.array(((tooth.departure_root.x, tooth.departure_root.y),)),
            angle_rad,
            translation_m,
        )[0]
        returned = _inverse_points(
            np.array(((tooth.return_root.x, tooth.return_root.y),)),
            angle_rad,
            translation_m,
        )[0]
        records.append(
            (
                departure,
                returned,
                _inverse_points(tooth.departure_flank_points_m, angle_rad, translation_m),
                _inverse_points(tooth.tip_points_m, angle_rad, translation_m),
                _inverse_points(tooth.return_flank_points_m, angle_rad, translation_m),
                tooth.width_m,
                tooth.height_m,
                tooth.confidence,
            )
        )
    records.sort(key=lambda record: 0.5 * (record[0][0] + record[1][0]))
    return tuple(records)


def _assert_model_has_measured_three_teeth(
    model: CarrierBoundaryModel,
    *,
    cell_size_m: float = _DEFAULT_CELL_M,
) -> None:
    assert model.main_edge is not None
    assert len(model.teeth) == 3
    assert [tooth.width_m / _UM for tooth in model.teeth] == pytest.approx(
        [6.0, 9.0, 12.0],
        abs=cell_size_m / _UM,
    )
    assert [tooth.height_m / _UM for tooth in model.teeth] == pytest.approx(
        [7.0, 11.0, 9.5],
        abs=cell_size_m / _UM,
    )
    assert all(0.0 <= tooth.confidence <= 1.0 for tooth in model.teeth)


def test_topology_config_normalizes_scales_and_rejects_invalid_values() -> None:
    cell = 3.0 * _UM
    config = CarrierTopologyConfig(
        corner_scales_m=(8.0 * cell, 2.0 * cell, 4.0 * cell, 4.0 * cell),
        line_offset_tolerance_m=cell,
    )

    assert config.corner_scales_m == pytest.approx((2.0 * cell, 4.0 * cell, 8.0 * cell))

    invalid_scales: tuple[object, ...] = (
        (),
        (cell,),
        (cell, cell),
        (0.0, cell),
        (-cell, cell),
        (True, cell),
        (math.nan, cell),
        (math.inf, cell),
    )
    for scales in invalid_scales:
        with pytest.raises((TypeError, ValueError)):
            CarrierTopologyConfig(  # type: ignore[arg-type]
                corner_scales_m=scales,
                line_offset_tolerance_m=cell,
            )

    for line_tolerance in (0.0, -cell, True, math.nan, math.inf):
        with pytest.raises((TypeError, ValueError)):
            CarrierTopologyConfig(
                corner_scales_m=(2.0 * cell, 4.0 * cell),
                line_offset_tolerance_m=line_tolerance,  # type: ignore[arg-type]
            )

    for field_name in ("minimum_corner_turn_rad", "line_angle_tolerance_rad"):
        for invalid_angle in (0.0, -0.1, math.pi / 2.0, math.pi, True, math.nan, math.inf):
            with pytest.raises((TypeError, ValueError)):
                CarrierTopologyConfig(
                    corner_scales_m=(2.0 * cell, 4.0 * cell),
                    line_offset_tolerance_m=cell,
                    **{field_name: invalid_angle},
                )

    for invalid_fraction in (-0.01, 1.01, True, math.nan, math.inf):
        with pytest.raises((TypeError, ValueError)):
            CarrierTopologyConfig(
                corner_scales_m=(2.0 * cell, 4.0 * cell),
                line_offset_tolerance_m=cell,
                minimum_confirmed_fraction=invalid_fraction,  # type: ignore[arg-type]
            )
    for endpoint in (0.0, 1.0):
        assert (
            CarrierTopologyConfig(
                corner_scales_m=(2.0 * cell, 4.0 * cell),
                line_offset_tolerance_m=cell,
                minimum_confirmed_fraction=endpoint,
            ).minimum_confirmed_fraction
            == endpoint
        )


def test_public_signature_exports_and_forbidden_import_boundary(monkeypatch) -> None:
    module = importlib.import_module("autoacem.analysis.carrier_topology")
    assert tuple(inspect.signature(interpret_carrier_topology).parameters) == (
        "graph",
        "evidence",
        "config",
    )
    public_values = (
        BoundaryCorner,
        BoundaryEvidenceGap,
        BoundaryTooth,
        CarrierBoundaryModel,
        CarrierTopologyConfig,
        MainEdgeFamily,
        interpret_carrier_topology,
    )
    for public_value in public_values:
        assert getattr(analysis, public_value.__name__) is public_value
        assert public_value.__name__ in analysis.__all__

    forbidden_fragments = (
        "theta",
        "park",
        "truth",
        "profile",
        "nominal",
        "pitch",
        "halfgridsample",
        "gridprofile",
        "surveycontract",
    )
    public_fields = {
        field.name.lower()
        for public_type in (
            BoundaryCorner,
            BoundaryEvidenceGap,
            BoundaryTooth,
            CarrierBoundaryModel,
            CarrierTopologyConfig,
            MainEdgeFamily,
        )
        for field in dataclasses.fields(public_type)
    }
    source_path = Path(inspect.getsourcefile(module) or "")
    assert source_path.name == "carrier_topology.py"
    syntax = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    identifiers = set(public_fields)
    for node in ast.walk(syntax):
        if isinstance(node, ast.Name):
            identifiers.add(node.id.lower())
        elif isinstance(node, ast.arg):
            identifiers.add(node.arg.lower())
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            identifiers.add(node.name.lower())
    assert not {
        identifier
        for identifier in identifiers
        if any(fragment in identifier for fragment in forbidden_fragments)
    }

    allowed_autoacem_imports = {
        "autoacem.analysis.spatial_boundary",
        "autoacem.analysis.spatial_flood",
        "autoacem.instrument.types",
    }
    imported_modules: list[str] = []
    for node in ast.walk(syntax):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                relative_name = "." * node.level + (node.module or "")
                imported_modules.append(
                    importlib.util.resolve_name(relative_name, module.__package__)
                )
            elif node.module is not None:
                imported_modules.append(node.module)
    for imported in imported_modules:
        root = imported.partition(".")[0]
        assert (
            root in sys.stdlib_module_names
            or imported == "numpy"
            or imported.startswith("numpy.")
            or imported in allowed_autoacem_imports
        ), f"forbidden topology import: {imported}"

    side_evidence = _task2_evidence(_single_tooth_contour_m()[0])
    side_graph = trace_boundary_graph(side_evidence)
    side_config = _default_config(side_evidence.cell_size_m)
    first = interpret_carrier_topology(side_graph, side_evidence, side_config)
    for name, value in (
        ("theta", math.radians(73.0)),
        ("Park", (207.0 * _UM, 66.0 * _UM)),
        ("truth_outline", object()),
    ):
        monkeypatch.setattr(module, name, value, raising=False)
    second = interpret_carrier_topology(side_graph, side_evidence, side_config)
    assert _model_fingerprint(first) == _model_fingerprint(second)


def test_digest_mismatch_and_incompatible_grid_fail_before_interpretation() -> None:
    fixture = _analytic_fixture(include_hole=False, include_island=False)
    before = _input_fingerprint(fixture.graph, fixture.evidence)

    outside_graph = _make_graph(
        (
            _Route(
                np.array(((1.0, 1.0), (1.0 + _UM, 1.0)), dtype=np.float64),
                start_kind="frontier",
                end_kind="frontier",
            ),
        ),
        complete=False,
    )
    unresolved = _make_evidence(
        fixture.local_contour_m,
        resolved=False,
        include_hole=False,
        include_island=False,
    )
    task2_graph = trace_boundary_graph(fixture.evidence)

    invalid_calls: tuple[Callable[[], object], ...] = (
        lambda: interpret_carrier_topology(
            fixture.graph,
            replace(fixture.evidence, input_digest=_OTHER_DIGEST),
            fixture.config,
        ),
        lambda: interpret_carrier_topology(
            fixture.graph,
            replace(
                fixture.evidence,
                posterior_mean=np.ones((2, 3), dtype=np.float64),
            ),
            fixture.config,
        ),
        lambda: interpret_carrier_topology(
            fixture.graph,
            replace(
                fixture.evidence,
                flood_support=np.ones((3, 2), dtype=np.float64),
            ),
            fixture.config,
        ),
        lambda: interpret_carrier_topology(
            fixture.graph,
            replace(fixture.evidence, origin_x_m=math.nan),
            fixture.config,
        ),
        lambda: interpret_carrier_topology(
            fixture.graph,
            replace(fixture.evidence, cell_size_m=math.inf),
            fixture.config,
        ),
        lambda: interpret_carrier_topology(outside_graph, fixture.evidence, fixture.config),
        lambda: interpret_carrier_topology(fixture.graph, unresolved, fixture.config),
        lambda: interpret_carrier_topology(
            task2_graph,
            replace(fixture.evidence, input_digest=_OTHER_DIGEST),
            fixture.config,
        ),
    )
    for invalid_call in invalid_calls:
        with pytest.raises((TypeError, ValueError)):
            invalid_call()

    assert _input_fingerprint(fixture.graph, fixture.evidence) == before


def _rebuild_graph(
    graph: BoundaryGraph,
    *,
    threshold: float | None = None,
) -> BoundaryGraph:
    copied_arcs = tuple(
        replace(
            arc,
            points_m=arc.points_m.copy(),
            tangents=arc.tangents.copy(),
            vacuum_to_metal_normals=arc.vacuum_to_metal_normals.copy(),
            support=arc.support.copy(),
            direct_fraction=arc.direct_fraction.copy(),
        )
        for arc in graph.arcs
    )
    return replace(
        graph,
        arcs=copied_arcs,
        threshold=graph.threshold if threshold is None else threshold,
    )


def _graphs_differing_only_in_arc_connectivity(
    contour_m: np.ndarray,
) -> tuple[BoundaryGraph, BoundaryGraph]:
    split = _make_graph(_split_closed_route(contour_m, len(contour_m) // 2))
    shared_vertex_id = split.arcs[1].vertex_ids[0]
    duplicate_vertex_id = len(split.vertices)
    with_duplicate = replace(
        split,
        vertices=(
            *split.vertices,
            replace(split.vertices[shared_vertex_id]),
        ),
    )
    changed_arcs = list(with_duplicate.arcs)
    changed_arcs[1] = replace(
        changed_arcs[1],
        vertex_ids=(duplicate_vertex_id, changed_arcs[1].vertex_ids[1]),
    )
    changed = replace(with_duplicate, arcs=tuple(changed_arcs))
    return with_duplicate, changed


def test_analysis_digest_is_deterministic_and_sensitive_to_all_consumed_inputs() -> None:
    fixture = _analytic_fixture(include_hole=False, include_island=False)
    baseline = interpret_carrier_topology(fixture.graph, fixture.evidence, fixture.config)
    copied_graph = _rebuild_graph(fixture.graph)
    copied_evidence = replace(
        fixture.evidence,
        domain_mask=fixture.evidence.domain_mask.copy(order="F"),
        posterior_mean=fixture.evidence.posterior_mean.copy(order="F"),
        direct_coverage=fixture.evidence.direct_coverage.copy(order="F"),
        direct_metal_probability=fixture.evidence.direct_metal_probability.copy(order="F"),
    )
    copied = interpret_carrier_topology(copied_graph, copied_evidence, fixture.config)
    assert copied.analysis_digest == baseline.analysis_digest
    assert copied_graph.vertices == fixture.graph.vertices
    for original_arc, copied_arc in zip(fixture.graph.arcs, copied_graph.arcs, strict=True):
        assert original_arc.vertex_ids == copied_arc.vertex_ids
        assert not np.shares_memory(original_arc.points_m, copied_arc.points_m)
    assert len(baseline.analysis_digest) == 64
    assert baseline.analysis_digest == baseline.analysis_digest.lower()
    int(baseline.analysis_digest, 16)

    arc = fixture.graph.arcs[0]
    shifted_points = arc.points_m.copy()
    shifted_points[5, 1] += 0.05 * _UM
    graph_point = replace(
        fixture.graph,
        arcs=(replace(arc, points_m=shifted_points),),
    )
    lower_direct = arc.direct_fraction.copy()
    lower_direct[3] = 0.875
    graph_direct = replace(
        fixture.graph,
        arcs=(replace(arc, direct_fraction=lower_direct),),
    )
    lower_support = arc.support.copy()
    lower_support[4] = 0.75
    graph_support = replace(
        fixture.graph,
        arcs=(replace(arc, support=lower_support),),
    )
    tangent_rotation = _rotation(math.radians(0.5))
    graph_tangent = replace(
        fixture.graph,
        arcs=(
            replace(
                arc,
                tangents=arc.tangents @ tangent_rotation.T,
            ),
        ),
    )
    graph_normal = replace(
        fixture.graph,
        arcs=(
            replace(
                arc,
                vacuum_to_metal_normals=arc.vacuum_to_metal_normals @ tangent_rotation.T,
            ),
        ),
    )
    graph_status = replace(
        fixture.graph,
        arcs=(replace(arc, status="hypothesized"),),
    )
    graph_threshold = _rebuild_graph(fixture.graph, threshold=0.55)
    graph_vertex_sigma = replace(
        fixture.graph,
        vertices=(
            replace(
                fixture.graph.vertices[0],
                position_sigma_m=fixture.graph.vertices[0].position_sigma_m + 0.1 * _UM,
            ),
        ),
    )
    graph_vertex_kind = replace(
        fixture.graph,
        vertices=(replace(fixture.graph.vertices[0], kind="corner"),),
    )
    graph_vertex_evidence = replace(
        fixture.graph,
        vertices=(
            replace(
                fixture.graph.vertices[0],
                evidence_ids=(*fixture.graph.vertices[0].evidence_ids, "digest-probe"),
            ),
        ),
    )
    unused_vertex = replace(
        fixture.graph.vertices[0],
        position=StagePosition(x=50.0 * _UM, y=50.0 * _UM),
        evidence_ids=("unused-digest-probe",),
    )
    graph_unused_vertex = replace(
        fixture.graph,
        vertices=(*fixture.graph.vertices, unused_vertex),
    )
    graph_unused_vertex_position = replace(
        graph_unused_vertex,
        vertices=(
            *fixture.graph.vertices,
            replace(
                unused_vertex,
                position=StagePosition(x=50.1 * _UM, y=50.0 * _UM),
            ),
        ),
    )
    graph_config_digest = replace(fixture.graph, config_digest="d" * 64)
    graph_completion = replace(
        fixture.graph,
        complete=False,
        incomplete_reason="digest_probe",
    )
    graph_incomplete_reason = replace(
        graph_completion,
        incomplete_reason="digest_probe_changed",
    )
    graph_variants = (
        graph_point,
        graph_direct,
        graph_support,
        graph_tangent,
        graph_normal,
        graph_status,
        graph_threshold,
        graph_vertex_sigma,
        graph_vertex_kind,
        graph_vertex_evidence,
        graph_unused_vertex,
        graph_unused_vertex_position,
        graph_config_digest,
        graph_completion,
        graph_incomplete_reason,
    )

    mask = fixture.evidence.domain_mask.copy()
    mask_row = mask.shape[0] // 2
    mask_column = mask.shape[1] // 2
    mask[mask_row, mask_column] = False
    masked_posterior = fixture.evidence.posterior_mean.copy()
    masked_posterior[mask_row, mask_column] = np.nan
    masked_flood_support = fixture.evidence.flood_support.copy()
    masked_flood_support[mask_row, mask_column] = 0.0
    masked_sampling = fixture.evidence.sampling_confidence.copy()
    masked_sampling[mask_row, mask_column] = 0.0
    masked_classification = fixture.evidence.classification_confidence.copy()
    masked_classification[mask_row, mask_column] = 0.0
    masked_coverage = fixture.evidence.direct_coverage.copy()
    masked_coverage[mask_row, mask_column] = 0.0
    masked_direct = fixture.evidence.direct_metal_probability.copy()
    masked_direct[mask_row, mask_column] = np.nan
    masked_strength = fixture.evidence.direct_boundary_strength.copy()
    masked_strength[mask_row, mask_column] = np.nan
    masked_orientation = fixture.evidence.direct_orientation_tensor.copy()
    masked_orientation[mask_row, mask_column] = np.nan
    masked_evidence = replace(
        fixture.evidence,
        domain_mask=mask,
        posterior_mean=masked_posterior,
        flood_support=masked_flood_support,
        sampling_confidence=masked_sampling,
        classification_confidence=masked_classification,
        direct_coverage=masked_coverage,
        direct_metal_probability=masked_direct,
        direct_boundary_strength=masked_strength,
        direct_orientation_tensor=masked_orientation,
    )
    posterior = fixture.evidence.posterior_mean.copy()
    posterior[20, 20] = 0.73
    direct = fixture.evidence.direct_metal_probability.copy()
    direct[20, 21] = 0.67
    coverage = fixture.evidence.direct_coverage.copy()
    coverage[20, 22] = 0.5
    evidence_variants = (
        replace(fixture.evidence, origin_x_m=fixture.evidence.origin_x_m + 0.1 * _UM),
        replace(fixture.evidence, cell_size_m=fixture.evidence.cell_size_m * 1.001),
        masked_evidence,
        replace(fixture.evidence, posterior_mean=posterior),
        replace(fixture.evidence, direct_metal_probability=direct),
        replace(fixture.evidence, direct_coverage=coverage),
    )
    config_variants = (
        replace(fixture.config, corner_scales_m=(3 * _UM, 7 * _UM, 11 * _UM)),
        replace(
            fixture.config,
            line_offset_tolerance_m=fixture.config.line_offset_tolerance_m * 1.1,
        ),
        replace(
            fixture.config,
            minimum_corner_turn_rad=fixture.config.minimum_corner_turn_rad * 1.1,
        ),
        replace(
            fixture.config,
            line_angle_tolerance_rad=fixture.config.line_angle_tolerance_rad * 0.9,
        ),
        replace(
            fixture.config,
            minimum_confirmed_fraction=fixture.config.minimum_confirmed_fraction + 0.05,
        ),
    )

    variant_digests: list[str] = []
    for graph in graph_variants:
        variant_digests.append(
            interpret_carrier_topology(graph, fixture.evidence, fixture.config).analysis_digest
        )
    for evidence in evidence_variants:
        variant_digests.append(
            interpret_carrier_topology(fixture.graph, evidence, fixture.config).analysis_digest
        )
    for config in config_variants:
        variant_digests.append(
            interpret_carrier_topology(fixture.graph, fixture.evidence, config).analysis_digest
        )
    paired_identity = interpret_carrier_topology(
        replace(fixture.graph, input_digest=_OTHER_DIGEST),
        replace(fixture.evidence, input_digest=_OTHER_DIGEST),
        fixture.config,
    )
    variant_digests.append(paired_identity.analysis_digest)
    connectivity_a, connectivity_b = _graphs_differing_only_in_arc_connectivity(
        fixture.local_contour_m
    )
    connectivity_digest_a = interpret_carrier_topology(
        connectivity_a,
        fixture.evidence,
        fixture.config,
    ).analysis_digest
    connectivity_digest_b = interpret_carrier_topology(
        connectivity_b,
        fixture.evidence,
        fixture.config,
    ).analysis_digest
    assert connectivity_digest_a != connectivity_digest_b
    assert all(digest != baseline.analysis_digest for digest in variant_digests)
    assert len(set(variant_digests)) == len(variant_digests)


def test_outputs_are_owned_immutable_and_inputs_remain_byte_identical() -> None:
    source_contour = _three_tooth_contour_m()
    base_fixture = _analytic_fixture(
        contour_m=source_contour,
        include_hole=False,
        include_island=False,
    )
    source_probability = base_fixture.evidence.posterior_mean.copy()
    source_direct = base_fixture.evidence.direct_metal_probability.copy()
    fixture = replace(
        base_fixture,
        evidence=replace(
            base_fixture.evidence,
            posterior_mean=source_probability,
            direct_metal_probability=source_direct,
        ),
    )
    before = _input_fingerprint(fixture.graph, fixture.evidence)

    model = interpret_carrier_topology(fixture.graph, fixture.evidence, fixture.config)
    _assert_model_has_measured_three_teeth(model)
    output_bytes = tuple(
        values.tobytes()
        for tooth in model.teeth
        for values in (
            tooth.departure_flank_points_m,
            tooth.tip_points_m,
            tooth.return_flank_points_m,
        )
    )

    source_contour[:] = 123.0
    source_probability[:] = 0.0
    source_direct[:] = 0.0
    assert (
        tuple(
            values.tobytes()
            for tooth in model.teeth
            for values in (
                tooth.departure_flank_points_m,
                tooth.tip_points_m,
                tooth.return_flank_points_m,
            )
        )
        == output_bytes
    )
    for tooth in model.teeth:
        for values in (
            tooth.departure_flank_points_m,
            tooth.tip_points_m,
            tooth.return_flank_points_m,
        ):
            assert not values.flags.writeable
            with pytest.raises(ValueError):
                values[0, 0] = 0.0
            with pytest.raises(ValueError):
                values.setflags(write=True)
            for arc in fixture.graph.arcs:
                assert not np.shares_memory(values, arc.points_m)
    assert _input_fingerprint(fixture.graph, fixture.evidence) == before


def test_empty_unresolved_and_all_hypothesized_inputs_publish_no_claims() -> None:
    contour = _three_tooth_contour_m()
    config = _default_config()
    unresolved = _make_evidence(
        contour,
        resolved=False,
        include_hole=False,
        include_island=False,
    )
    empty_graph = _make_graph((), complete=False)
    empty = interpret_carrier_topology(empty_graph, unresolved, config)
    assert empty.main_edge is None
    assert empty.corners == ()
    assert empty.teeth == ()
    assert not empty.complete

    resolved = _make_evidence(contour, include_hole=False, include_island=False)
    transformed = _transform_points(contour, 0.0, (0.0, 0.0))
    hypothesis_graph = _make_graph(
        (_Route(transformed, status="hypothesized"),),
        complete=False,
    )
    hypothesis = interpret_carrier_topology(hypothesis_graph, resolved, config)
    assert hypothesis.main_edge is None
    assert hypothesis.corners == ()
    assert hypothesis.teeth == ()
    assert not hypothesis.complete

    fragment_graph = _make_graph(
        (
            _Route(
                _UM * np.array(((-10.0, 0.0), (10.0, 0.0))),
                start_kind="frontier",
                end_kind="frontier",
            ),
        ),
        complete=False,
    )
    fragment = interpret_carrier_topology(fragment_graph, resolved, config)
    assert fragment.main_edge is None
    assert fragment.teeth == ()
    assert not fragment.complete


def _corner_test_graph(points_um: Sequence[tuple[float, float]]) -> BoundaryGraph:
    points = _UM * np.asarray(points_um, dtype=np.float64)
    return _make_graph(
        (_Route(points, start_kind="frontier", end_kind="frontier"),),
        complete=False,
    )


def _half_plane_evidence() -> SpatialMetalPosterior:
    contour = _UM * np.array(
        (
            (-40.0, 0.0),
            (40.0, 0.0),
            (40.0, 35.0),
            (-40.0, 35.0),
            (-40.0, 0.0),
        ),
        dtype=np.float64,
    )
    return _make_evidence(contour, include_hole=False, include_island=False)


def test_multiscale_corners_reject_straight_staircase_kink_and_broad_bend() -> None:
    evidence = _half_plane_evidence()
    config = CarrierTopologyConfig(
        corner_scales_m=(4.0 * _UM, 7.0 * _UM, 10.0 * _UM),
        line_offset_tolerance_m=3.0 * _UM,
        minimum_corner_turn_rad=math.radians(40.0),
    )
    no_corner_routes: dict[str, Sequence[tuple[float, float]]] = {
        "straight": ((-24, 0), (-12, 0), (0, 0), (12, 0), (24, 0)),
        "staircase": (
            (-24, 0),
            (-18, 0),
            (-18, 0.8),
            (-12, 0.8),
            (-12, 0),
            (-6, 0),
            (-6, 0.8),
            (0, 0.8),
            (0, 0),
            (12, 0),
            (24, 0),
        ),
        "isolated_kink": ((-24, 0), (-2, 0), (0, -1), (2, 0), (24, 0)),
        "broad_bend": (
            (-24, 0),
            (-18, -0.5),
            (-12, -1.5),
            (-6, -2.5),
            (0, -3),
            (6, -2.5),
            (12, -1.5),
            (18, -0.5),
            (24, 0),
        ),
    }
    for name, points in no_corner_routes.items():
        model = interpret_carrier_topology(_corner_test_graph(points), evidence, config)
        assert model.corners == (), name

    sharp = interpret_carrier_topology(
        _corner_test_graph(((-24, 0), (-12, 0), (0, 0), (0, 12), (0, 24))),
        evidence,
        config,
    )
    assert len(sharp.corners) == 1
    sharp_corner = sharp.corners[0]
    assert len(sharp_corner.persistent_scales_m) >= 2
    assert sharp_corner.signed_turn_rad == pytest.approx(
        math.pi / 2.0,
        abs=math.radians(15.0),
    )
    assert math.hypot(sharp_corner.position.x or 0.0, sharp_corner.position.y or 0.0) <= 2.0 * _UM

    rounded = interpret_carrier_topology(
        _corner_test_graph(
            (
                (-24, 0),
                (-12, 0),
                (-5, 0),
                (-3, 0.5),
                (-1, 2),
                (0, 5),
                (0, 12),
                (0, 24),
            )
        ),
        evidence,
        config,
    )
    assert len(rounded.corners) == 1
    rounded_corner = rounded.corners[0]
    assert rounded_corner.signed_turn_rad >= config.minimum_corner_turn_rad
    assert rounded_corner.persistent_scales_m == pytest.approx(config.corner_scales_m)
    assert (
        math.hypot(
            (rounded_corner.position.x or 0.0) + 1.0 * _UM,
            (rounded_corner.position.y or 0.0) - 2.0 * _UM,
        )
        <= evidence.cell_size_m
    )


def _resample_polyline(points_m: np.ndarray, spacing_m: float) -> np.ndarray:
    points = np.asarray(points_m, dtype=np.float64)
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    targets = np.arange(0.0, cumulative[-1], spacing_m)
    if not np.isclose(targets[-1], cumulative[-1]):
        targets = np.append(targets, cumulative[-1])
    x_m = np.interp(targets, cumulative, points[:, 0])
    y_m = np.interp(targets, cumulative, points[:, 1])
    return np.column_stack((x_m, y_m))


def test_corner_detection_is_point_density_and_cell_resolution_invariant() -> None:
    sparse = _UM * np.array(
        ((-28, 0), (-10, 0), (-4, 0), (-1, 2), (0, 6), (0, 14), (0, 28)),
        dtype=np.float64,
    )
    dense = _resample_polyline(sparse, 0.5 * _UM)
    results: list[BoundaryCorner] = []
    for points, cell in ((sparse, 1.0 * _UM), (dense, 1.0 * _UM), (dense, 2.0 * _UM)):
        graph = _make_graph(
            (_Route(points, start_kind="frontier", end_kind="frontier"),),
            complete=False,
        )
        evidence = _make_evidence(
            _three_tooth_contour_m(),
            cell_size_m=cell,
            shape=(128, 128) if cell == _UM else _DEFAULT_SHAPE,
            include_hole=False,
            include_island=False,
        )
        config = CarrierTopologyConfig(
            corner_scales_m=(4.0 * _UM, 7.0 * _UM, 10.0 * _UM),
            line_offset_tolerance_m=1.5 * cell,
            minimum_corner_turn_rad=math.radians(35.0),
        )
        model = interpret_carrier_topology(graph, evidence, config)
        assert len(model.corners) == 1
        results.append(model.corners[0])

    reference = results[0]
    for result in results[1:]:
        assert (
            math.hypot(
                (result.position.x or 0.0) - (reference.position.x or 0.0),
                (result.position.y or 0.0) - (reference.position.y or 0.0),
            )
            <= 2.0 * _UM
        )
        assert result.signed_turn_rad == pytest.approx(reference.signed_turn_rad, abs=0.08)

    topology_models: list[CarrierBoundaryModel] = []
    for cell, shape in ((1.0 * _UM, (128, 128)), (2.0 * _UM, _DEFAULT_SHAPE)):
        fixture = _analytic_fixture(
            cell_size_m=cell,
            shape=shape,
            include_hole=False,
            include_island=False,
        )
        assert fixture.evidence.domain_mask.shape == shape
        topology_models.append(
            interpret_carrier_topology(fixture.graph, fixture.evidence, fixture.config)
        )
    fine, coarse = topology_models
    assert len(fine.teeth) == len(coarse.teeth) == 3
    assert len(fine.corners) == len(coarse.corners)
    assert fine.main_edge is not None
    assert coarse.main_edge is not None
    assert [tooth.width_m for tooth in fine.teeth] == pytest.approx(
        [tooth.width_m for tooth in coarse.teeth],
        abs=2.0 * _UM,
    )
    assert [tooth.height_m for tooth in fine.teeth] == pytest.approx(
        [tooth.height_m for tooth in coarse.teeth],
        abs=2.0 * _UM,
    )


def _seam_kink_contour_m() -> np.ndarray:
    lower_angles = np.linspace(math.pi + 0.24, 2.0 * math.pi, 24, endpoint=False)
    upper_angles = np.linspace(0.0, math.pi - 0.24, 24, endpoint=True)
    smooth_angles = np.concatenate((lower_angles, upper_angles))
    smooth = np.column_stack((20.0 * np.cos(smooth_angles), 12.0 * np.sin(smooth_angles)))
    points_um = np.vstack(((-26.0, 0.0), smooth, (-26.0, 0.0)))
    return _UM * points_um


def _split_closed_route(
    points_m: np.ndarray,
    split_index: int,
    *,
    seam_kind: str = "ordinary",
) -> tuple[_Route, _Route]:
    canonical = _canonicalize_closed(points_m)[0]
    first = canonical[: split_index + 1]
    second = np.vstack((canonical[split_index:-1], canonical[0]))
    return (
        _Route(first, start_kind=seam_kind, end_kind="ordinary", evidence_id="first-half"),
        _Route(second, start_kind="ordinary", end_kind=seam_kind, evidence_id="second-half"),
    )


def test_closed_seam_and_confirmed_arc_subdivision_publish_one_corner() -> None:
    contour = _seam_kink_contour_m()
    evidence = _make_evidence(contour, include_hole=False, include_island=False)
    config = CarrierTopologyConfig(
        corner_scales_m=(3.0 * _UM, 5.0 * _UM, 8.0 * _UM),
        line_offset_tolerance_m=3.0 * _UM,
        minimum_corner_turn_rad=math.radians(45.0),
    )
    closed = interpret_carrier_topology(
        _make_graph((_Route(contour),)),
        evidence,
        config,
    )
    subdivided = interpret_carrier_topology(
        _make_graph(_split_closed_route(contour, 22)),
        evidence,
        config,
    )

    def seam_corners(model: CarrierBoundaryModel) -> tuple[BoundaryCorner, ...]:
        return tuple(
            corner
            for corner in model.corners
            if math.hypot((corner.position.x or 0.0) + 26.0 * _UM, corner.position.y or 0.0)
            <= _DEFAULT_CELL_M
        )

    assert len(seam_corners(closed)) == 1
    assert len(seam_corners(subdivided)) == 1
    np.testing.assert_allclose(
        (
            seam_corners(closed)[0].position.x,
            seam_corners(closed)[0].position.y,
        ),
        (
            seam_corners(subdivided)[0].position.x,
            seam_corners(subdivided)[0].position.y,
        ),
        atol=_DEFAULT_CELL_M,
    )

    blocked = interpret_carrier_topology(
        _make_graph(_split_closed_route(contour, 22, seam_kind="frontier"), complete=False),
        evidence,
        config,
    )
    assert seam_corners(blocked) == ()


def test_main_edge_aggregates_collinear_gaps_over_longer_single_rim_arc() -> None:
    fixture = _analytic_fixture(include_hole=False, include_island=False)

    model = interpret_carrier_topology(fixture.graph, fixture.evidence, fixture.config)

    assert model.main_edge is not None
    main = model.main_edge
    assert main.arc_indices == (0,)
    np.testing.assert_allclose((main.tangent_x, main.tangent_y), (1.0, 0.0), atol=0.08)
    assert abs(main.point_y_m) <= _DEFAULT_CELL_M
    assert 40.0 * _UM <= main.confirmed_length_m <= 50.0 * _UM
    rim_length = np.linalg.norm(np.diff(fixture.local_contour_m[16:], axis=0), axis=1).sum()
    assert rim_length > max(8.0, 10.0, 19.0) * _UM
    assert main.confirmed_length_m > 19.0 * _UM


def _densify_slice(
    points_m: np.ndarray,
    start_index: int,
    stop_index: int,
    factor: int,
) -> np.ndarray:
    before = points_m[:start_index]
    section = points_m[start_index : stop_index + 1]
    after = points_m[stop_index + 1 :]
    dense_parts: list[np.ndarray] = []
    for first, second in itertools.pairwise(section):
        weights = np.linspace(0.0, 1.0, factor, endpoint=False)[:, None]
        dense_parts.append(first + weights * (second - first))
    dense_parts.append(section[-1:])
    return np.vstack((before, *dense_parts, after))


def test_main_edge_score_uses_physical_length_not_point_count() -> None:
    contour = _three_tooth_contour_m()
    dense_rim = _densify_slice(contour, 16, len(contour) - 1, 20)
    uneven_main = _densify_slice(dense_rim, 0, 8, 7)
    baseline_fixture = _analytic_fixture(
        contour_m=contour,
        include_hole=False,
        include_island=False,
    )
    dense_fixture = _analytic_fixture(
        contour_m=uneven_main,
        include_hole=False,
        include_island=False,
    )

    baseline = interpret_carrier_topology(
        baseline_fixture.graph,
        baseline_fixture.evidence,
        baseline_fixture.config,
    )
    dense = interpret_carrier_topology(
        dense_fixture.graph,
        dense_fixture.evidence,
        dense_fixture.config,
    )

    assert baseline.main_edge is not None
    assert dense.main_edge is not None
    np.testing.assert_allclose(
        (dense.main_edge.point_x_m, dense.main_edge.point_y_m),
        (baseline.main_edge.point_x_m, baseline.main_edge.point_y_m),
        atol=_DEFAULT_CELL_M,
    )
    np.testing.assert_allclose(
        (dense.main_edge.tangent_x, dense.main_edge.tangent_y),
        (baseline.main_edge.tangent_x, baseline.main_edge.tangent_y),
        atol=0.03,
    )
    assert dense.main_edge.confirmed_length_m == pytest.approx(
        baseline.main_edge.confirmed_length_m,
        abs=0.25 * _UM,
    )


def test_equal_length_main_families_are_ranked_by_fitted_normal_body_depth() -> None:
    x_m, y_m, _, _ = _grid_coordinates(
        shape=_DEFAULT_SHAPE,
        cell_size_m=_DEFAULT_CELL_M,
        translation_m=(0.0, 0.0),
    )
    deep_body = (x_m >= -25.0 * _UM) & (x_m <= 25.0 * _UM) & (y_m >= 0.0) & (y_m <= 30.0 * _UM)
    shallow_strip = (
        (x_m >= -25.0 * _UM) & (x_m <= 25.0 * _UM) & (y_m >= -20.0 * _UM) & (y_m <= -16.0 * _UM)
    )
    connecting_bridge = (
        (x_m >= 20.0 * _UM) & (x_m <= 25.0 * _UM) & (y_m >= -20.0 * _UM) & (y_m <= 0.0)
    )
    probability = np.where(deep_body | shallow_strip | connecting_bridge, 0.9, 0.1)
    enclosing_contour = _UM * np.array(
        ((-25.0, 0.0), (25.0, 0.0), (25.0, 30.0), (-25.0, 30.0), (-25.0, 0.0)),
        dtype=np.float64,
    )
    evidence = _make_evidence(
        enclosing_contour,
        posterior_probability=probability,
        direct_probability=probability,
        include_hole=False,
        include_island=False,
    )
    graph = _make_graph(
        (
            _Route(
                _UM * np.array(((-16.0, 0.0), (16.0, 0.0))),
                start_kind="frontier",
                end_kind="frontier",
                evidence_id="deep-family",
            ),
            _Route(
                _UM * np.array(((-16.0, -20.0), (16.0, -20.0))),
                start_kind="frontier",
                end_kind="frontier",
                evidence_id="shallow-family",
            ),
        ),
        complete=False,
    )

    model = interpret_carrier_topology(graph, evidence, _default_config())

    assert model.main_edge is not None
    assert model.main_edge.arc_indices == (0,)
    assert model.main_edge.point_y_m == pytest.approx(0.0, abs=1e-15)


def _line_segment(
    center_m: tuple[float, float],
    angle_deg: float,
    length_m: float,
) -> np.ndarray:
    tangent = np.array(
        (math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))),
        dtype=np.float64,
    )
    center = np.asarray(center_m, dtype=np.float64)
    return np.vstack((center - 0.5 * length_m * tangent, center + 0.5 * length_m * tangent))


def test_doubled_angle_family_crosses_pi_and_near_ninety_seams() -> None:
    base_angle = 90.0
    base_tangent = np.array((0.0, 1.0))
    centers = tuple(along * _UM * base_tangent for along in (-24.0, 0.0, 24.0))
    family_routes = tuple(
        _Route(
            _line_segment(tuple(center), angle, 18.0 * _UM),
            start_kind="frontier",
            end_kind="frontier",
            evidence_id=f"family-{index}",
        )
        for index, (center, angle) in enumerate(zip(centers, (89.4, 90.6, 89.8), strict=True))
    )
    outsider = _Route(
        _line_segment((0.0, 0.0), 103.5, 16.0 * _UM),
        start_kind="frontier",
        end_kind="frontier",
        evidence_id="outside-angle-tolerance",
    )
    graph = _make_graph((*family_routes, outsider), complete=False)
    rectangle = _UM * np.array(
        ((-36, 0), (36, 0), (36, 30), (-36, 30), (-36, 0)),
        dtype=np.float64,
    )
    evidence = _make_evidence(
        rectangle,
        angle_rad=math.radians(base_angle),
        include_hole=False,
        include_island=False,
    )
    config = replace(
        _default_config(),
        line_angle_tolerance_rad=math.radians(3.0),
    )

    model = interpret_carrier_topology(graph, evidence, config)

    assert model.main_edge is not None
    assert set(model.main_edge.arc_indices) == {0, 1, 2}
    tangent = np.array((model.main_edge.tangent_x, model.main_edge.tangent_y))
    assert np.dot(tangent, base_tangent) > 0.995
    assert 3 not in model.main_edge.arc_indices


def _ellipse_contour_m(
    center_um: tuple[float, float],
    radii_um: tuple[float, float],
    *,
    clockwise: bool,
    points: int = 64,
) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, points, endpoint=False)
    if clockwise:
        angles = angles[::-1]
    contour = np.column_stack(
        (
            center_um[0] + radii_um[0] * np.cos(angles),
            center_um[1] + radii_um[1] * np.sin(angles),
        )
    )
    return _UM * np.vstack((contour, contour[0]))


def _contour_with_inward_cut_m() -> np.ndarray:
    contour = _three_tooth_contour_m()[:-1]
    right_main_index = 16
    inward_cut = _UM * np.array(((22.0, 0.0), (24.0, 6.0), (29.0, 6.0), (31.0, 0.0)))
    revised = np.vstack(
        (
            contour[:right_main_index],
            inward_cut,
            _UM * np.array(((36.0, 0.0),)),
            contour[right_main_index + 1 :],
        )
    )
    return np.vstack((revised, revised[0]))


def test_component_context_excludes_hole_bottom_cut_and_disconnected_island() -> None:
    body = _contour_with_inward_cut_m()
    hole = _ellipse_contour_m((-13.0, 16.0), (5.0, 4.0), clockwise=True)
    island = _ellipse_contour_m((47.0, -15.0), (4.0, 5.0), clockwise=False)
    graph = _make_graph(
        (
            _Route(body, evidence_id="carrier-body"),
            _Route(hole, evidence_id="enclosed-hole"),
            _Route(island, evidence_id="disconnected-island"),
        )
    )
    evidence = _make_evidence(body, include_hole=True, include_island=True)

    model = interpret_carrier_topology(graph, evidence, _default_config())

    assert model.main_edge is not None
    assert model.main_edge.arc_indices == (0,)
    assert 1 not in model.main_edge.arc_indices
    assert 2 not in model.main_edge.arc_indices
    assert all(tooth.height_m > 0.0 for tooth in model.teeth)
    assert len(model.teeth) == 3


def _small_body_m(center_x_um: float, half_width_um: float) -> np.ndarray:
    x0 = center_x_um - half_width_um
    x1 = center_x_um + half_width_um
    return _UM * np.array(
        (
            (x0, 0.0),
            (center_x_um - 3.0, 0.0),
            (center_x_um - 2.0, -5.0),
            (center_x_um + 2.0, -5.0),
            (center_x_um + 3.0, 0.0),
            (x1, 0.0),
            (x1, 10.0),
            (center_x_um + 5.0, 17.0),
            (center_x_um, 19.0),
            (center_x_um - 5.0, 17.0),
            (x0, 10.0),
            (x0, 0.0),
        ),
        dtype=np.float64,
    )


def _two_component_evidence(
    first: np.ndarray,
    second: np.ndarray,
) -> SpatialMetalPosterior:
    x_m, y_m, _, _ = _grid_coordinates(
        shape=_DEFAULT_SHAPE,
        cell_size_m=_DEFAULT_CELL_M,
        translation_m=(0.0, 0.0),
    )
    phase = _inside_polygon(x_m, y_m, first) | _inside_polygon(x_m, y_m, second)
    probability = np.where(phase, 0.9, 0.1)
    return _make_evidence(
        first,
        posterior_probability=probability,
        direct_probability=probability,
        include_hole=False,
        include_island=False,
    )


def _direct_component_area_cells(
    evidence: SpatialMetalPosterior,
    polygon_m: np.ndarray,
) -> float:
    x_m, y_m, _, _ = _grid_coordinates(
        shape=evidence.domain_mask.shape,
        cell_size_m=evidence.cell_size_m,
        translation_m=(0.0, 0.0),
    )
    component = _inside_polygon(x_m, y_m, polygon_m) & evidence.domain_mask
    return float(np.sum(np.clip(evidence.direct_coverage[component], 0.0, 1.0)))


def _equal_family_fixture(
    *,
    angle_rad: float = 0.0,
    reverse_routes: bool = False,
    longer_family: str | None = None,
) -> tuple[BoundaryGraph, SpatialMetalPosterior]:
    square = _UM * np.array(
        ((-20.0, 0.0), (20.0, 0.0), (20.0, 40.0), (-20.0, 40.0), (-20.0, 0.0)),
        dtype=np.float64,
    )
    horizontal_stop = -2.0 if longer_family == "horizontal" else -4.0
    vertical_start = 0.0 if longer_family == "vertical" else 2.0
    local_fragments = (
        _UM * np.array(((-18.0, 0.0), (horizontal_stop, 0.0))),
        _UM * np.array(((4.0, 0.0), (18.0, 0.0))),
        _UM * np.array(((20.0, vertical_start), (20.0, 16.0))),
        _UM * np.array(((20.0, 24.0), (20.0, 38.0))),
    )
    routes = [
        _Route(
            _transform_points(points, angle_rad, (0.0, 0.0)),
            start_kind="frontier",
            end_kind="frontier",
            evidence_id=f"family-fragment-{index}",
        )
        for index, points in enumerate(local_fragments)
    ]
    if reverse_routes:
        routes.reverse()
    graph = _make_graph(tuple(routes), complete=False)
    evidence = _make_evidence(
        square,
        angle_rad=angle_rad,
        include_hole=False,
        include_island=False,
    )
    return graph, evidence


def _saddle_posterior(*, negative_saddle: bool) -> SpatialMetalPosterior:
    probability = np.full((13, 13), 0.1, dtype=np.float64)
    probability[2:7, 1:6] = 0.9
    probability[7:10, 6:12] = 0.9
    if negative_saddle:
        probability[6, 5] = 0.6
        probability[7, 6] = 0.6
    shape = probability.shape
    return SpatialMetalPosterior(
        origin_x_m=-6.5 * _UM,
        origin_y_m=-6.5 * _UM,
        cell_size_m=_UM,
        domain_mask=np.ones(shape, dtype=bool),
        posterior_mean=probability,
        flood_support=np.ones(shape, dtype=np.float64),
        sampling_confidence=np.ones(shape, dtype=np.float64),
        classification_confidence=np.ones(shape, dtype=np.float64),
        direct_coverage=np.ones(shape, dtype=np.float64),
        direct_metal_probability=probability,
        direct_boundary_strength=np.zeros(shape, dtype=np.float64),
        direct_orientation_tensor=np.zeros((*shape, 2, 2), dtype=np.float64),
        levels=CarrierLevels(vacuum=0.0, bulk=1.0),
        length_scale_m=_UM,
        prior_precision=0.1,
        input_count=1,
        exclusions=(),
        input_digest=_DIGEST,
    )


def _saddle_fragment_graph() -> BoundaryGraph:
    fragments_um = (
        ((-5.0, -4.5), (-3.0, -4.5)),
        ((-2.0, -4.5), (-1.0, -4.5)),
        ((1.0, 0.5), (3.0, 0.5)),
        ((3.5, 0.5), (5.0, 0.5)),
    )
    return _make_graph(
        tuple(
            _Route(
                _UM * np.asarray(fragment, dtype=np.float64),
                start_kind="frontier",
                end_kind="frontier",
                evidence_id=f"saddle-fragment-{index}",
            )
            for index, fragment in enumerate(fragments_um)
        ),
        complete=False,
    )


def test_equal_body_or_family_evidence_is_reported_as_ambiguity() -> None:
    first = _small_body_m(-20.0, 11.0)
    second = _small_body_m(20.0, 11.0)
    tied_graph = _make_graph(
        (
            _Route(first, evidence_id="first-body"),
            _Route(second, evidence_id="second-body"),
        )
    )
    tied_evidence = _two_component_evidence(first, second)
    first_area = _direct_component_area_cells(tied_evidence, first)
    second_area = _direct_component_area_cells(tied_evidence, second)
    assert first_area == second_area == 96.0

    tied = interpret_carrier_topology(tied_graph, tied_evidence, _default_config())

    assert tied.main_edge is None
    assert tied.ambiguous_arc_indices
    assert not tied.complete

    repeated_coverage = tied_evidence.direct_coverage.copy()
    x_m, y_m, _, _ = _grid_coordinates(
        shape=tied_evidence.domain_mask.shape,
        cell_size_m=tied_evidence.cell_size_m,
        translation_m=(0.0, 0.0),
    )
    repeated_coverage[_inside_polygon(x_m, y_m, first)] = 3.0
    repeated_evidence = replace(tied_evidence, direct_coverage=repeated_coverage)
    assert float(np.sum(repeated_coverage[_inside_polygon(x_m, y_m, first)])) > float(
        np.sum(repeated_coverage[_inside_polygon(x_m, y_m, second)])
    )
    assert _direct_component_area_cells(repeated_evidence, first) == first_area
    repeated = interpret_carrier_topology(tied_graph, repeated_evidence, _default_config())
    assert repeated.main_edge is None
    assert not repeated.complete

    larger_second = _small_body_m(20.0, 13.0)
    resolved_graph = _make_graph(
        (
            _Route(first, evidence_id="first-body"),
            _Route(larger_second, evidence_id="larger-second-body"),
        )
    )
    resolved_evidence = _two_component_evidence(first, larger_second)
    resolved = interpret_carrier_topology(resolved_graph, resolved_evidence, _default_config())
    assert resolved.main_edge is not None
    assert resolved.main_edge.point_x_m > 0.0
    assert resolved.main_edge.arc_indices == (1,)

    larger_first = _small_body_m(-20.0, 13.0)
    mirrored_graph = _make_graph(
        (
            _Route(larger_first, evidence_id="larger-first-body"),
            _Route(second, evidence_id="second-body"),
        )
    )
    mirrored_evidence = _two_component_evidence(larger_first, second)
    mirrored = interpret_carrier_topology(mirrored_graph, mirrored_evidence, _default_config())
    assert mirrored.main_edge is not None
    assert mirrored.main_edge.point_x_m < 0.0
    assert mirrored.main_edge.arc_indices == (0,)

    reordered_graph = _make_graph(
        (
            _Route(second, evidence_id="second-body"),
            _Route(first, evidence_id="first-body"),
        )
    )
    reordered = interpret_carrier_topology(reordered_graph, tied_evidence, _default_config())
    assert reordered.main_edge is None
    assert not reordered.complete

    for angle_deg in (0.0, 37.0, 90.0, 143.0):
        for reverse_routes in (False, True):
            family_graph, family_evidence = _equal_family_fixture(
                angle_rad=math.radians(angle_deg),
                reverse_routes=reverse_routes,
            )
            family_tie = interpret_carrier_topology(
                family_graph,
                family_evidence,
                _default_config(),
            )
            assert family_tie.main_edge is None, (angle_deg, reverse_routes)
            assert family_tie.ambiguous_arc_indices
            assert not family_tie.complete

    for longer_family, expected_local_tangent in (
        ("horizontal", np.array((1.0, 0.0))),
        ("vertical", np.array((0.0, 1.0))),
    ):
        for angle_deg, reverse_routes in ((0.0, False), (37.0, True)):
            angle_rad = math.radians(angle_deg)
            family_graph, family_evidence = _equal_family_fixture(
                angle_rad=angle_rad,
                reverse_routes=reverse_routes,
                longer_family=longer_family,
            )
            winner = interpret_carrier_topology(
                family_graph,
                family_evidence,
                _default_config(),
            )
            assert winner.main_edge is not None, (longer_family, angle_deg)
            local_tangent = np.array(
                (winner.main_edge.tangent_x, winner.main_edge.tangent_y)
            ) @ _rotation(angle_rad)
            assert np.dot(local_tangent, expected_local_tangent) > 0.995


def test_exact_bilinear_saddle_controls_body_connectivity_and_family_eligibility() -> None:
    connected_evidence = _saddle_posterior(negative_saddle=False)
    disconnected_evidence = _saddle_posterior(negative_saddle=True)
    connected_boundary = trace_boundary_graph(connected_evidence)
    disconnected_boundary = trace_boundary_graph(disconnected_evidence)
    connected_loops = tuple(
        arc
        for arc in connected_boundary.arcs
        if arc.status == "confirmed" and arc.vertex_ids[0] == arc.vertex_ids[1]
    )
    disconnected_loops = tuple(
        arc
        for arc in disconnected_boundary.arcs
        if arc.status == "confirmed" and arc.vertex_ids[0] == arc.vertex_ids[1]
    )
    assert len(connected_loops) == 1
    assert len(disconnected_loops) == 2

    graph = _saddle_fragment_graph()
    config = CarrierTopologyConfig(
        corner_scales_m=(0.5 * _UM, 1.0 * _UM),
        line_offset_tolerance_m=0.25 * _UM,
    )
    connected = interpret_carrier_topology(graph, connected_evidence, config)
    disconnected = interpret_carrier_topology(graph, disconnected_evidence, config)

    assert connected.main_edge is not None
    assert set(connected.main_edge.arc_indices) == {2, 3}
    assert connected.main_edge.point_y_m == pytest.approx(0.5 * _UM, abs=1e-12)
    assert connected.teeth == ()
    assert not connected.complete

    assert disconnected.main_edge is not None
    assert set(disconnected.main_edge.arc_indices) == {0, 1}
    assert disconnected.main_edge.point_y_m == pytest.approx(-4.5 * _UM, abs=1e-12)
    assert disconnected.teeth == ()
    assert not disconnected.complete


def _distance_to_polyline_m(
    x_m: np.ndarray,
    y_m: np.ndarray,
    points_m: np.ndarray,
) -> np.ndarray:
    minimum = np.full(np.shape(x_m), np.inf, dtype=np.float64)
    for first, second in itertools.pairwise(points_m):
        delta = second - first
        denominator = float(np.dot(delta, delta))
        projection = ((x_m - first[0]) * delta[0] + (y_m - first[1]) * delta[1]) / denominator
        projection = np.clip(projection, 0.0, 1.0)
        closest_x = first[0] + projection * delta[0]
        closest_y = first[1] + projection * delta[1]
        minimum = np.minimum(minimum, np.hypot(x_m - closest_x, y_m - closest_y))
    return minimum


def _task2_evidence(
    contour_m: np.ndarray,
    *,
    angle_rad: float = 0.0,
    translation_m: tuple[float, float] = (0.0, 0.0),
    cell_size_m: float = 1.0 * _UM,
    shape: tuple[int, int] = (128, 128),
    flood_offset_local_m: tuple[float, float] = (0.0, 6.0 * _UM),
    include_hole: bool = False,
    include_island: bool = False,
    coverage_selector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    missing_selector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> SpatialMetalPosterior:
    x_m, y_m, _, _ = _grid_coordinates(
        shape=shape,
        cell_size_m=cell_size_m,
        translation_m=translation_m,
    )
    centered = np.column_stack(((x_m - translation_m[0]).ravel(), (y_m - translation_m[1]).ravel()))
    local = centered @ _rotation(angle_rad)
    local_x = local[:, 0].reshape(shape)
    local_y = local[:, 1].reshape(shape)
    direct_phase = _phase_for_contour(
        local_x,
        local_y,
        contour_m,
        include_hole=include_hole,
        include_island=include_island,
    )
    flood_offset = np.asarray(flood_offset_local_m, dtype=np.float64)
    flood_phase = _phase_for_contour(
        local_x - flood_offset[0],
        local_y - flood_offset[1],
        contour_m,
        include_hole=include_hole,
        include_island=include_island,
    )
    direct_probability = np.where(direct_phase, 0.9, 0.1)
    posterior_probability = np.where(flood_phase, 0.9, 0.1)
    distance = _distance_to_polyline_m(local_x, local_y, contour_m)
    if include_hole:
        distance = np.minimum(
            distance,
            _distance_to_polyline_m(
                local_x,
                local_y,
                _ellipse_contour_m((-13.0, 16.0), (5.0, 4.0), clockwise=True),
            ),
        )
    if include_island:
        distance = np.minimum(
            distance,
            _distance_to_polyline_m(
                local_x,
                local_y,
                _ellipse_contour_m((47.0, -15.0), (4.0, 5.0), clockwise=False),
            ),
        )
    coverage = distance <= 2.25 * cell_size_m
    if coverage_selector is not None:
        coverage &= coverage_selector(local_x, local_y)
    if missing_selector is not None:
        coverage &= ~missing_selector(local_x, local_y)
    return _make_evidence(
        contour_m,
        angle_rad=angle_rad,
        translation_m=translation_m,
        cell_size_m=cell_size_m,
        shape=shape,
        radius_m=0.48 * min(shape) * cell_size_m,
        direct_coverage=coverage.astype(np.float64),
        direct_probability=direct_probability,
        posterior_probability=posterior_probability,
        include_hole=False,
        include_island=False,
    )


def test_displaced_direct_family_is_authoritative_and_never_snapped_to_flood() -> None:
    rectangle = _UM * np.array(
        ((-36.0, 0.0), (36.0, 0.0), (36.0, 28.0), (-36.0, 28.0), (-36.0, 0.0)),
        dtype=np.float64,
    )
    evidence = _task2_evidence(
        rectangle,
        coverage_selector=lambda x, y: (np.abs(x) <= 28.0 * _UM) & (np.abs(y) <= 4.0 * _UM),
    )
    graph = trace_boundary_graph(evidence)
    confirmed_points = np.concatenate(
        [arc.points_m for arc in graph.arcs if arc.status == "confirmed"]
    )
    confirmed_before = confirmed_points.tobytes()
    assert any(arc.status == "hypothesized" for arc in graph.arcs)

    model = interpret_carrier_topology(graph, evidence, _default_config(_UM))

    assert model.main_edge is not None
    assert abs(model.main_edge.point_y_m) <= 1.5 * _UM
    assert all(graph.arcs[index].status == "confirmed" for index in model.main_edge.arc_indices)
    assert confirmed_points.tobytes() == confirmed_before
    assert abs(model.main_edge.point_y_m - 6.0 * _UM) > 3.0 * _UM


def test_three_unequal_teeth_measure_roots_width_height_and_confidence() -> None:
    fixture = _analytic_fixture(include_hole=True, include_island=True)

    model = interpret_carrier_topology(fixture.graph, fixture.evidence, fixture.config)

    _assert_model_has_measured_three_teeth(model)
    local_teeth = _tooth_local_geometry(model, angle_rad=0.0, translation_m=(0.0, 0.0))
    expected_roots_um = ((-28.0, -22.0), (-14.0, -5.0), (5.0, 17.0))
    for record, (expected_departure, expected_return) in zip(
        local_teeth,
        expected_roots_um,
        strict=True,
    ):
        departure, returned = record[:2]
        assert departure[0] / _UM == pytest.approx(expected_departure, abs=2.0)
        assert returned[0] / _UM == pytest.approx(expected_return, abs=2.0)
        assert departure[0] < returned[0]
        assert np.max(record[3][:, 1]) <= 0.0


def _single_tooth_contour_m(*, dense: bool = False) -> tuple[np.ndarray, np.ndarray]:
    lower = _UM * np.array(
        ((-30, 0), (-6, 0), (-4, -8), (2, -8), (6, 0), (30, 0)),
        dtype=np.float64,
    )
    fractions = np.array((1.0, 0.6, 0.8, 0.9, 0.7, 1.0), dtype=np.float64)
    if dense:
        lower = _UM * np.array(
            (
                (-30, 0),
                (-6, 0),
                (-5, -4),
                (-4, -8),
                (-2, -8),
                (0, -8),
                (2, -8),
                (4, -4),
                (6, 0),
                (30, 0),
            ),
            dtype=np.float64,
        )
        fractions = np.array((1.0, 0.6, 0.7, 0.8, 0.833, 0.867, 0.9, 0.8, 0.7, 1.0))
    rim = _UM * np.array(
        ((30, 14), (18, 27), (0, 31), (-18, 27), (-30, 14), (-30, 0)),
        dtype=np.float64,
    )
    contour = np.vstack((lower, rim))
    direct = np.concatenate((fractions, np.ones(len(rim), dtype=np.float64)))
    direct[-1] = direct[0]
    return contour, direct


def test_tooth_support_is_length_weighted_and_independent_per_section() -> None:
    models: list[CarrierBoundaryModel] = []
    for dense in (False, True):
        contour, direct = _single_tooth_contour_m(dense=dense)
        graph = _make_graph((_Route(contour, direct_fraction=direct),))
        evidence = _make_evidence(contour, include_hole=False, include_island=False)
        model = interpret_carrier_topology(graph, evidence, _default_config())
        assert len(model.teeth) == 1
        models.append(model)

    sparse, dense = models
    expected_departure = 0.7
    expected_tip = 0.85
    expected_return = 0.8
    expected_confidence = min(expected_departure, expected_tip, expected_return)
    assert sparse.teeth[0].confidence == pytest.approx(expected_confidence, abs=1e-3)
    assert dense.teeth[0].confidence == pytest.approx(expected_confidence, abs=2e-3)
    assert dense.teeth[0].width_m == pytest.approx(sparse.teeth[0].width_m, abs=0.1 * _UM)
    assert dense.teeth[0].height_m == pytest.approx(sparse.teeth[0].height_m, abs=0.1 * _UM)


def _single_tooth_split_routes(
    *,
    departure_status: str = "confirmed",
    tip_status: str = "confirmed",
    return_status: str = "confirmed",
    departure_fraction: float = 1.0,
    tip_fraction: float = 1.0,
    return_fraction: float = 1.0,
    departure_kind: str = "ordinary",
    return_kind: str = "ordinary",
) -> tuple[np.ndarray, tuple[_Route, ...]]:
    contour, _ = _single_tooth_contour_m()
    routes = (
        _Route(contour[0:2], end_kind=departure_kind, evidence_id="main-before"),
        _Route(
            contour[1:3],
            status=departure_status,
            direct_fraction=departure_fraction,
            start_kind=departure_kind,
            evidence_id="departure-flank",
        ),
        _Route(
            contour[2:4],
            status=tip_status,
            direct_fraction=tip_fraction,
            evidence_id="tip",
        ),
        _Route(
            contour[3:5],
            status=return_status,
            direct_fraction=return_fraction,
            end_kind=return_kind,
            evidence_id="return-flank",
        ),
        _Route(
            contour[4:],
            start_kind=return_kind,
            evidence_id="main-and-rim",
        ),
    )
    return contour, routes


def test_unsupported_tooth_variants_remain_ambiguous() -> None:
    variant_builders: dict[str, Callable[[], tuple[np.ndarray, tuple[_Route, ...]]]] = {
        "flood_only": lambda: _single_tooth_split_routes(
            departure_status="hypothesized",
            tip_status="hypothesized",
            return_status="hypothesized",
        ),
        "unsupported_departure": lambda: _single_tooth_split_routes(departure_fraction=0.2),
        "hypothesized_tip": lambda: _single_tooth_split_routes(tip_status="hypothesized"),
        "frontier_at_root": lambda: _single_tooth_split_routes(
            return_status="frontier",
            return_kind="frontier",
        ),
        "domain_truncation": lambda: _single_tooth_split_routes(
            return_status="domain_truncated",
            return_kind="domain_truncated",
        ),
    }
    for name, builder in variant_builders.items():
        contour, routes = builder()
        graph = _make_graph(routes, complete=False)
        evidence = _make_evidence(contour, include_hole=False, include_island=False)
        model = interpret_carrier_topology(graph, evidence, _default_config())
        assert model.teeth == (), name
        assert model.ambiguous_arc_indices, name
        assert not model.complete, name
        if name == "domain_truncation":
            assert all(gap.kind != "open_excursion" for gap in model.evidence_gaps)

    clipped_contour, clipped_routes = _single_tooth_split_routes(
        return_status="domain_truncated",
        return_kind="domain_truncated",
    )
    unrelated = _ellipse_contour_m((47.0, -15.0), (4.0, 5.0), clockwise=False)
    clipped_graph = _make_graph(
        (*clipped_routes, _Route(unrelated, evidence_id="unrelated-closed-component")),
        complete=False,
    )
    clipped_evidence = _make_evidence(
        clipped_contour,
        include_hole=False,
        include_island=True,
    )
    clipped = interpret_carrier_topology(clipped_graph, clipped_evidence, _default_config())
    assert clipped.teeth == ()
    assert clipped.ambiguous_arc_indices
    assert not clipped.complete
    assert len(clipped_graph.arcs) - 1 not in clipped.ambiguous_arc_indices
    assert all(gap.kind != "open_excursion" for gap in clipped.evidence_gaps)

    contour, routes = _single_tooth_split_routes()
    evidence = _make_evidence(contour, include_hole=False, include_island=False)
    same_class = evidence.direct_metal_probability.copy()
    x_m, y_m, _, _ = _grid_coordinates(
        shape=same_class.shape,
        cell_size_m=evidence.cell_size_m,
        translation_m=(0.0, 0.0),
    )
    around_departure = (
        (x_m >= -7.0 * _UM) & (x_m <= -3.0 * _UM) & (y_m >= -9.0 * _UM) & (y_m <= 1.0 * _UM)
    )
    same_class[around_departure] = 0.9
    inconsistent = replace(evidence, direct_metal_probability=same_class)
    same_class_model = interpret_carrier_topology(
        _make_graph(routes),
        inconsistent,
        _default_config(),
    )
    assert same_class_model.teeth == ()
    assert same_class_model.ambiguous_arc_indices
    assert same_class_model.evidence_gaps
    assert all(gap.kind == "direct_straddle" for gap in same_class_model.evidence_gaps)
    assert all(
        gap.arc_index in same_class_model.ambiguous_arc_indices
        for gap in same_class_model.evidence_gaps
    )
    assert not same_class_model.complete


def test_frontier_ended_outward_excursion_requests_root_closure_evidence() -> None:
    contour, routes = _single_tooth_split_routes(
        return_status="frontier",
        return_kind="frontier",
    )
    graph = _make_graph(routes, complete=False)
    evidence = _make_evidence(contour, include_hole=False, include_island=False)

    model = interpret_carrier_topology(graph, evidence, _default_config())

    open_gaps = tuple(gap for gap in model.evidence_gaps if gap.kind == "open_excursion")
    assert model.teeth == ()
    assert model.ambiguous_arc_indices
    assert len(open_gaps) == 1
    assert open_gaps[0].arc_index in model.ambiguous_arc_indices
    assert open_gaps[0].point_index == 1
    expected_root = contour[4]
    assert (open_gaps[0].position.x, open_gaps[0].position.y) == pytest.approx(
        expected_root,
        abs=_DEFAULT_CELL_M,
    )


def test_unrelated_confirmed_arc_corners_cannot_certify_tooth_roots() -> None:
    contour = _UM * np.array(
        (
            (-30.0, 0.0),
            (-10.0, 0.0),
            (-4.0, -2.0),
            (-2.0, -10.0),
            (2.0, -10.0),
            (4.0, -2.0),
            (10.0, 0.0),
            (30.0, 0.0),
            (30.0, 14.0),
            (18.0, 27.0),
            (0.0, 31.0),
            (-18.0, 27.0),
            (-30.0, 14.0),
            (-30.0, 0.0),
        ),
        dtype=np.float64,
    )
    roots = (contour[2], contour[5])
    foreign_routes = tuple(
        _Route(
            np.vstack(
                (
                    root,
                    root + _UM * np.array((-8.0, 10.0)),
                    root + _UM * np.array((8.0, 10.0)),
                    root,
                )
            ),
            evidence_id=f"foreign-corner-{index}",
        )
        for index, root in enumerate(roots)
    )
    graph = _make_graph(
        (_Route(contour, evidence_id="carrier-body"), *foreign_routes),
    )
    evidence = _make_evidence(contour, include_hole=False, include_island=False)
    config = replace(
        _default_config(),
        minimum_corner_turn_rad=math.radians(65.0),
    )

    model = interpret_carrier_topology(graph, evidence, config)

    assert model.main_edge is not None
    assert model.main_edge.arc_indices == (0,)
    for root in roots:
        assert any(
            corner.arc_index in (1, 2)
            and np.linalg.norm(
                np.array((corner.position.x, corner.position.y), dtype=np.float64) - root
            )
            <= _DEFAULT_CELL_M
            for corner in model.corners
        )
    assert model.teeth == ()
    assert model.ambiguous_arc_indices == (0,)
    assert not model.complete


def _nonteeth_contour_m() -> np.ndarray:
    return _UM * np.array(
        (
            (-36, 0),
            (-18, 0),
            (-16, -1),
            (-14, 0),
            (2, 0),
            (5, 8),
            (11, 8),
            (14, 0),
            (36, 0),
            (36, 15),
            (22, 28),
            (0, 31),
            (-22, 28),
            (-36, 15),
            (-36, 0),
        ),
        dtype=np.float64,
    )


def test_inward_notch_hole_island_and_shallow_bump_are_not_teeth() -> None:
    body = _nonteeth_contour_m()
    hole = _ellipse_contour_m((-13.0, 16.0), (5.0, 4.0), clockwise=True)
    island = _ellipse_contour_m((47.0, -15.0), (4.0, 5.0), clockwise=False)
    graph = _make_graph(
        (
            _Route(body, evidence_id="body-with-notch-and-bump"),
            _Route(hole, evidence_id="hole"),
            _Route(island, evidence_id="island"),
        )
    )
    evidence = _make_evidence(body, include_hole=True, include_island=True)
    x_m, y_m, _, _ = _grid_coordinates(
        shape=evidence.domain_mask.shape,
        cell_size_m=evidence.cell_size_m,
        translation_m=(0.0, 0.0),
    )
    graph_island_phase = _inside_polygon(x_m, y_m, island)
    evidence_island_phase = ((x_m - 47.0 * _UM) / (4.0 * _UM)) ** 2 + (
        (y_m + 15.0 * _UM) / (5.0 * _UM)
    ) ** 2 <= 1.0
    np.testing.assert_array_equal(graph_island_phase, evidence_island_phase)

    model = interpret_carrier_topology(graph, evidence, _default_config())

    assert model.main_edge is not None
    assert model.teeth == ()
    assert 1 not in model.ambiguous_arc_indices
    assert 2 not in model.ambiguous_arc_indices
    assert model.complete


def _end_wall_contour_m() -> np.ndarray:
    return _UM * np.array(
        (
            (-36, 0),
            (20, 0),
            (24, 5),
            (27, 13),
            (21, 23),
            (8, 29),
            (-8, 30),
            (-24, 24),
            (-36, 13),
            (-36, 0),
        ),
        dtype=np.float64,
    )


def test_end_wall_never_closes_through_rim_or_unrelated_component() -> None:
    contour = _end_wall_contour_m()
    evidence = _make_evidence(contour, include_hole=False, include_island=False)
    full_graph = _make_graph((_Route(contour, evidence_id="full-wall-and-rim"),))
    full = interpret_carrier_topology(full_graph, evidence, _default_config())
    assert full.main_edge is not None
    assert full.teeth == ()
    assert full.ambiguous_arc_indices == ()
    assert full.complete

    partial_routes = (
        _Route(contour[:2], evidence_id="main-edge"),
        _Route(
            contour[1:4],
            status="frontier",
            start_kind="ordinary",
            end_kind="frontier",
            evidence_id="partial-wall",
        ),
    )
    partial_graph = _make_graph(partial_routes, complete=False)
    partial = interpret_carrier_topology(partial_graph, evidence, _default_config())
    assert partial.teeth == ()
    assert 1 in partial.ambiguous_arc_indices
    assert not partial.complete

    task2_full_graph = trace_boundary_graph(_task2_evidence(contour))
    task2_full = interpret_carrier_topology(
        task2_full_graph, _task2_evidence(contour), _default_config(_UM)
    )
    assert task2_full.teeth == ()
    task2_partial_evidence = _task2_evidence(
        contour,
        missing_selector=lambda x, y: (x > 19.0 * _UM) & (y > -1.0 * _UM),
    )
    task2_partial_graph = trace_boundary_graph(task2_partial_evidence)
    task2_partial = interpret_carrier_topology(
        task2_partial_graph,
        task2_partial_evidence,
        _default_config(_UM),
    )
    assert task2_partial.teeth == ()
    assert not task2_partial.complete


def test_missing_tooth_and_irregular_gap_do_not_impute_or_cross_pair_roots() -> None:
    contour = _two_tooth_irregular_contour_m()
    fixture = _analytic_fixture(
        contour_m=contour,
        include_hole=False,
        include_island=False,
    )

    model = interpret_carrier_topology(fixture.graph, fixture.evidence, fixture.config)

    assert len(model.teeth) == 2
    assert [tooth.width_m / _UM for tooth in model.teeth] == pytest.approx(
        (8.0, 13.0),
        abs=_DEFAULT_CELL_M / _UM,
    )
    local = _tooth_local_geometry(model, angle_rad=0.0, translation_m=(0.0, 0.0))
    assert local[0][0][0] / _UM == pytest.approx(-26.0, abs=2.0)
    assert local[0][1][0] / _UM == pytest.approx(-18.0, abs=2.0)
    assert local[1][0][0] / _UM == pytest.approx(8.0, abs=2.0)
    assert local[1][1][0] / _UM == pytest.approx(21.0, abs=2.0)
    assert all(tooth.width_m < 20.0 * _UM for tooth in model.teeth)


def test_closed_route_seam_does_not_swap_departure_and_return() -> None:
    reference_fixture = _analytic_fixture(include_hole=False, include_island=False)
    seam_fixture = _analytic_fixture(
        angle_rad=math.radians(-90.0),
        include_hole=False,
        include_island=False,
    )
    reference = interpret_carrier_topology(
        reference_fixture.graph,
        reference_fixture.evidence,
        reference_fixture.config,
    )
    seam = interpret_carrier_topology(
        seam_fixture.graph,
        seam_fixture.evidence,
        seam_fixture.config,
    )

    reference_teeth = _tooth_local_geometry(
        reference,
        angle_rad=reference_fixture.angle_rad,
        translation_m=reference_fixture.translation_m,
    )
    seam_teeth = _tooth_local_geometry(
        seam,
        angle_rad=seam_fixture.angle_rad,
        translation_m=seam_fixture.translation_m,
    )
    assert len(reference_teeth) == len(seam_teeth) == 3
    for expected, actual in zip(reference_teeth, seam_teeth, strict=True):
        np.testing.assert_allclose(actual[0], expected[0], atol=_DEFAULT_CELL_M)
        np.testing.assert_allclose(actual[1], expected[1], atol=_DEFAULT_CELL_M)
        assert actual[0][0] < actual[1][0]
        np.testing.assert_allclose(actual[2], expected[2], atol=_DEFAULT_CELL_M)
        np.testing.assert_allclose(actual[4], expected[4], atol=_DEFAULT_CELL_M)


def _corner_local_records(
    model: CarrierBoundaryModel,
    *,
    angle_rad: float,
    translation_m: tuple[float, float],
) -> tuple[tuple[np.ndarray, float], ...]:
    records = []
    for corner in model.corners:
        local = _inverse_points(
            np.array(((corner.position.x, corner.position.y),)),
            angle_rad,
            translation_m,
        )[0]
        records.append((local, corner.signed_turn_rad))
    # Inverse rotation can leave physically tied coordinates separated by a few floating-point
    # ulps.  Stabilize only the test's unordered-record comparison at picometre precision; this
    # remains six orders of magnitude below the evidence-cell covariance tolerance.
    records.sort(
        key=lambda record: (
            round(float(record[0][0]), 12),
            round(float(record[0][1]), 12),
            record[1],
        )
    )
    return tuple(records)


def test_topology_is_covariant_for_exhaustive_and_random_rotations() -> None:
    rng = np.random.default_rng(20260824)
    angles_deg = tuple(float(value) for value in range(180)) + (
        44.9,
        45.0,
        45.1,
        89.9,
        90.0,
        90.1,
        *tuple(float(value) for value in rng.uniform(0.0, 180.0, size=64)),
    )
    assert len(angles_deg) == 250
    reference_fixture = _analytic_fixture(include_hole=True, include_island=True)
    reference = interpret_carrier_topology(
        reference_fixture.graph,
        reference_fixture.evidence,
        reference_fixture.config,
    )
    _assert_model_has_measured_three_teeth(reference)
    reference_teeth = _tooth_local_geometry(reference, angle_rad=0.0, translation_m=(0.0, 0.0))
    reference_corners = _corner_local_records(
        reference,
        angle_rad=0.0,
        translation_m=(0.0, 0.0),
    )
    assert reference.main_edge is not None
    reference_main_tangent = np.array(
        (reference.main_edge.tangent_x, reference.main_edge.tangent_y)
    )

    for angle_deg in angles_deg:
        angle_rad = math.radians(angle_deg)
        fixture = _analytic_fixture(
            angle_rad=angle_rad,
            include_hole=True,
            include_island=True,
        )
        model = interpret_carrier_topology(fixture.graph, fixture.evidence, fixture.config)
        assert model.main_edge is not None, angle_deg
        assert len(model.teeth) == len(reference.teeth), angle_deg
        assert len(model.corners) == len(reference.corners), angle_deg
        assert len(model.ambiguous_arc_indices) == len(reference.ambiguous_arc_indices), angle_deg
        assert model.complete is reference.complete, angle_deg
        assert model.main_edge.confirmed_length_m == pytest.approx(
            reference.main_edge.confirmed_length_m,
            abs=_DEFAULT_CELL_M,
        )
        local_main_point = _inverse_points(
            np.array(((model.main_edge.point_x_m, model.main_edge.point_y_m),)),
            angle_rad,
            (0.0, 0.0),
        )[0]
        reference_main_point = np.array(
            (reference.main_edge.point_x_m, reference.main_edge.point_y_m)
        )
        np.testing.assert_allclose(
            local_main_point,
            reference_main_point,
            atol=_DEFAULT_CELL_M,
            err_msg=f"main point at {angle_deg} degrees",
        )
        local_tangent = np.array(
            (model.main_edge.tangent_x, model.main_edge.tangent_y)
        ) @ _rotation(angle_rad)
        assert np.dot(local_tangent, reference_main_tangent) > 0.995, angle_deg

        actual_teeth = _tooth_local_geometry(
            model,
            angle_rad=angle_rad,
            translation_m=(0.0, 0.0),
        )
        for expected, actual in zip(reference_teeth, actual_teeth, strict=True):
            for expected_points, actual_points in zip(expected[:5], actual[:5], strict=True):
                np.testing.assert_allclose(
                    actual_points,
                    expected_points,
                    atol=_DEFAULT_CELL_M,
                    err_msg=f"tooth geometry at {angle_deg} degrees",
                )
            assert actual[5] == pytest.approx(expected[5], abs=_DEFAULT_CELL_M)
            assert actual[6] == pytest.approx(expected[6], abs=_DEFAULT_CELL_M)
            assert actual[7] == pytest.approx(expected[7], abs=1e-10)

        actual_corners = _corner_local_records(
            model,
            angle_rad=angle_rad,
            translation_m=(0.0, 0.0),
        )
        for (expected_position, expected_turn), (actual_position, actual_turn) in zip(
            reference_corners,
            actual_corners,
            strict=True,
        ):
            np.testing.assert_allclose(actual_position, expected_position, atol=_DEFAULT_CELL_M)
            assert abs(actual_turn) == pytest.approx(abs(expected_turn), abs=0.08)
            assert math.copysign(1.0, actual_turn) == math.copysign(1.0, expected_turn)


def test_topology_is_covariant_for_park_like_translations() -> None:
    translations_m = (
        (207.0 * _UM, 66.0 * _UM),
        (-800.0 * _UM, 350.0 * _UM),
        (13.7 * _UM, -42.3 * _UM),
    )
    reference_fixture = _analytic_fixture(include_hole=True, include_island=True)
    reference = interpret_carrier_topology(
        reference_fixture.graph,
        reference_fixture.evidence,
        reference_fixture.config,
    )
    reference_teeth = _tooth_local_geometry(reference, angle_rad=0.0, translation_m=(0.0, 0.0))
    reference_corners = _corner_local_records(
        reference,
        angle_rad=0.0,
        translation_m=(0.0, 0.0),
    )
    assert reference.main_edge is not None

    for translation_m in translations_m:
        fixture = _analytic_fixture(
            translation_m=translation_m,
            include_hole=True,
            include_island=True,
        )
        model = interpret_carrier_topology(fixture.graph, fixture.evidence, fixture.config)
        assert model.main_edge is not None
        assert model.complete is reference.complete
        assert len(model.ambiguous_arc_indices) == len(reference.ambiguous_arc_indices)
        assert model.main_edge.confirmed_length_m == pytest.approx(
            reference.main_edge.confirmed_length_m,
            abs=1e-15,
        )
        np.testing.assert_allclose(
            (model.main_edge.point_x_m, model.main_edge.point_y_m),
            (
                reference.main_edge.point_x_m + translation_m[0],
                reference.main_edge.point_y_m + translation_m[1],
            ),
            atol=1e-15,
        )
        assert model.main_edge.confirmed_length_m == pytest.approx(
            reference.main_edge.confirmed_length_m,
            abs=1e-15,
        )
        actual_teeth = _tooth_local_geometry(
            model,
            angle_rad=0.0,
            translation_m=translation_m,
        )
        for expected, actual in zip(reference_teeth, actual_teeth, strict=True):
            for expected_points, actual_points in zip(expected[:5], actual[:5], strict=True):
                np.testing.assert_allclose(actual_points, expected_points, atol=1e-15)
            assert actual[5:] == pytest.approx(expected[5:], abs=1e-15)
        actual_corners = _corner_local_records(
            model,
            angle_rad=0.0,
            translation_m=translation_m,
        )
        for expected, actual in zip(reference_corners, actual_corners, strict=True):
            np.testing.assert_allclose(actual[0], expected[0], atol=1e-15)
            assert actual[1] == pytest.approx(expected[1], abs=1e-12)


def _near_segment_selector(
    first_m: tuple[float, float],
    second_m: tuple[float, float],
    *,
    radius_m: float,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    segment = np.asarray((first_m, second_m), dtype=np.float64)

    def selected(x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        return _distance_to_polyline_m(x_m, y_m, segment) <= radius_m

    return selected


def test_task2_direct_tooth_integration_refuses_flood_bridge() -> None:
    contour = _three_tooth_contour_m()
    rng = np.random.default_rng(20260824)
    random_translations = tuple(
        tuple(float(value) for value in translation)
        for translation in rng.uniform(-25.0 * _UM, 25.0 * _UM, size=(8, 2))
    )
    integration_cases = (
        (0.0, (0.0, 0.0)),
        (13.0, (0.0, 0.0)),
        (30.0, (0.0, 0.0)),
        (44.9, (0.0, 0.0)),
        (45.0, (0.0, 0.0)),
        (45.1, (0.0, 0.0)),
        (87.0, (0.0, 0.0)),
        (89.9, (0.0, 0.0)),
        (90.0, (207.0 * _UM, 66.0 * _UM)),
        (90.1, (-13.7 * _UM, 42.3 * _UM)),
        *((13.0, translation) for translation in random_translations),
    )
    for angle_deg, translation_m in integration_cases:
        angle_rad = math.radians(angle_deg)
        evidence = _task2_evidence(
            contour,
            angle_rad=angle_rad,
            translation_m=translation_m,
            include_hole=True,
            include_island=True,
        )
        graph = trace_boundary_graph(
            evidence,
            BoundaryGraphConfig(
                threshold=0.5,
                minimum_sampling_confidence=0.05,
                minimum_direct_fraction=0.25,
            ),
        )
        assert any(arc.status == "confirmed" for arc in graph.arcs), angle_deg
        assert any(arc.status == "hypothesized" for arc in graph.arcs), angle_deg
        model = interpret_carrier_topology(graph, evidence, _default_config(_UM))
        assert len(model.teeth) == 3, (angle_deg, translation_m)
        assert [tooth.width_m / _UM for tooth in model.teeth] == pytest.approx(
            (6.0, 9.0, 12.0),
            abs=2.0,
        )
        for tooth in model.teeth:
            local_roots = _inverse_points(
                np.array(
                    (
                        (tooth.departure_root.x, tooth.departure_root.y),
                        (tooth.return_root.x, tooth.return_root.y),
                    )
                ),
                angle_rad,
                translation_m,
            )
            assert local_roots[0, 0] < local_roots[1, 0]

    contour, _ = _single_tooth_contour_m()
    unsupported_sections = {
        "departure": _near_segment_selector(
            (-6.0 * _UM, 0.0),
            (-4.0 * _UM, -8.0 * _UM),
            radius_m=2.5 * _UM,
        ),
        "tip": _near_segment_selector(
            (-4.0 * _UM, -8.0 * _UM),
            (2.0 * _UM, -8.0 * _UM),
            radius_m=2.5 * _UM,
        ),
        "return": _near_segment_selector(
            (2.0 * _UM, -8.0 * _UM),
            (6.0 * _UM, 0.0),
            radius_m=2.5 * _UM,
        ),
    }
    for name, selector in unsupported_sections.items():
        evidence = _task2_evidence(contour, missing_selector=selector)
        graph = trace_boundary_graph(evidence)
        model = interpret_carrier_topology(graph, evidence, _default_config(_UM))
        assert model.teeth == (), name
        assert model.ambiguous_arc_indices, name
        assert not model.complete, name

    clipped_contour = contour + np.array((30.0 * _UM, 0.0))
    clipped_evidence = _task2_evidence(clipped_contour, shape=(64, 64))
    clipped_graph = trace_boundary_graph(clipped_evidence)
    assert any(arc.status == "domain_truncated" for arc in clipped_graph.arcs)
    clipped_model = interpret_carrier_topology(
        clipped_graph,
        clipped_evidence,
        _default_config(_UM),
    )
    assert clipped_model.teeth == ()
    assert clipped_model.ambiguous_arc_indices
    assert not clipped_model.complete


def _retained_manual_13_degree_frames() -> tuple[tuple[Frame, ...], SurveyContract]:
    edge = FindCarrierEdge.Params(
        detector="DF-S",
        metal_appearance="dark",
        size_px=64,
        dwell_time_s=1e-6,
        pattern="ray_geometric",
        rays=4,
        step_m=120.0 * _UM,
        max_frames=80,
        max_bisect=12,
    )
    frame = FindCarrierFrame.Params(
        first_edge=edge,
        second_edge=edge,
        total_frames=160,
    )
    params = MapCarrierEdge.Params(
        frame=frame,
        step_m=50.0 * _UM,
        span_m=850.0 * _UM,
        max_frames=240,
        total_frames=400,
    )
    scenario = Scenario(
        seed=42,
        park_x_m=207.0 * _UM,
        park_y_m=66.0 * _UM,
        detector="DF-S",
        metal_appearance="dark",
        lamella_count=2,
        size_px=64,
        dwell_time_s=1e-6,
        rotation_rad=math.radians(13.0),
        carrier="measured-10gm04",
    )
    twin_config = TwinBackendConfig(
        sample="half_grid",
        seed=42,
        lamella_count=2,
        carrier="measured-10gm04",
        carrier_response="measured",
        carrier_rotation_rad=math.radians(13.0),
        stage_travel_m=2e-3,
        time_scale=0.0,
    )
    contract = SurveyContract.for_testing(radius_m=2e-3)
    retained: list[Frame] = []

    def retain_acquisition(event: dict[str, object]) -> None:
        if event["kind"] == "acquired":
            retained.append(event["frame"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="carrier-frame normal disagreement"):
        run_rung(
            scenario,
            MapCarrierEdge(),
            params,
            on_event=retain_acquisition,
            survey_contract=contract,
            twin_config=twin_config,
        )
    assert len(retained) == 21
    return tuple(retained), contract


def test_manual_13_degree_partial_replay_does_not_invent_a_tooth() -> None:
    frames, contract = _retained_manual_13_degree_frames()
    levels = estimate_levels([-np.asarray(frame.data, dtype=np.float64) for frame in frames])
    assert levels is not None
    radius_m = contract.stage_envelope.radius_m
    maximum_pixel_size_m = max(frame.metadata.pixel_size_m for frame in frames)
    evidence = build_spatial_metal_posterior(
        tuple(SpatialSurveyFrame(frame, "dark") for frame in frames),
        levels,
        SpatialInferenceDomain(
            center_x_m=contract.stage_envelope.center_x_m,
            center_y_m=contract.stage_envelope.center_y_m,
            radius_m=radius_m,
            cell_size_m=max(radius_m / 256.0, maximum_pixel_size_m),
        ),
        SpatialFloodConfig(),
    )
    graph = trace_boundary_graph(evidence)
    confirmed = tuple(arc for arc in graph.arcs if arc.status == "confirmed")
    assert len(confirmed) == 2
    assert any(arc.status == "hypothesized" for arc in graph.arcs)

    model = interpret_carrier_topology(graph, evidence, _default_config(evidence.cell_size_m))

    assert model.teeth == ()
    assert not model.complete
    assert model.ambiguous_arc_indices
