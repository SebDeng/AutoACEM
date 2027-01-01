"""Acceptance contract for evidence-only boundary probe ranking.

All dimensions below describe synthetic observations.  They are not a carrier profile, a Park
location, a seating angle, or a motion-policy bound.  The production policy must derive every
probe from the public evidence, graph, topology model, generic circular domain, and current stage.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from autoacem import analysis
from autoacem.analysis.boundary_policy import (
    BoundaryProbeConfig,
    BoundaryProbeRanking,
    ProbeIntent,
    rank_boundary_probes,
)
from autoacem.analysis.carrier import CarrierLevels
from autoacem.analysis.carrier_topology import (
    BoundaryCorner,
    BoundaryEvidenceGap,
    CarrierBoundaryModel,
    MainEdgeFamily,
)
from autoacem.analysis.spatial_boundary import BoundaryArc, BoundaryGraph, BoundaryVertex
from autoacem.analysis.spatial_flood import (
    SpatialInferenceDomain,
    SpatialMetalPosterior,
)
from autoacem.instrument.types import StagePosition

_UM = 1e-6
_INPUT_DIGEST = "a" * 64
_CONFIG_DIGEST = "b" * 64
_ANALYSIS_DIGEST = "c" * 64


@dataclass(frozen=True)
class _ArcSpec:
    points_m: np.ndarray
    status: str = "confirmed"
    start_kind: str = "ordinary"
    end_kind: str = "ordinary"
    support: float | np.ndarray = 1.0
    direct_fraction: float | np.ndarray = 1.0
    evidence_id: str = "synthetic"


def _rotation(angle_rad: float) -> np.ndarray:
    return np.array(
        (
            (math.cos(angle_rad), -math.sin(angle_rad)),
            (math.sin(angle_rad), math.cos(angle_rad)),
        ),
        dtype=np.float64,
    )


def _rotated_xy(x_m: float, y_m: float, angle_rad: float) -> tuple[float, float]:
    rotated = np.array((x_m, y_m), dtype=np.float64) @ _rotation(angle_rad).T
    return float(rotated[0]), float(rotated[1])


def _domain(
    *,
    center_m: tuple[float, float] = (0.0, 0.0),
    radius_m: float = 160.0 * _UM,
    cell_size_m: float = 10.0 * _UM,
) -> SpatialInferenceDomain:
    return SpatialInferenceDomain(
        center_x_m=center_m[0],
        center_y_m=center_m[1],
        radius_m=radius_m,
        cell_size_m=cell_size_m,
    )


def _grid(
    domain: SpatialInferenceDomain,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    size = math.ceil(2.0 * domain.radius_m / domain.cell_size_m)
    origin_x_m = domain.center_x_m - domain.radius_m
    origin_y_m = domain.center_y_m - domain.radius_m
    x_m = origin_x_m + (np.arange(size) + 0.5) * domain.cell_size_m
    y_m = origin_y_m + (np.arange(size) + 0.5) * domain.cell_size_m
    grid_x_m, grid_y_m = np.meshgrid(x_m, y_m)
    mask = (
        np.hypot(
            grid_x_m - domain.center_x_m,
            grid_y_m - domain.center_y_m,
        )
        <= domain.radius_m
    )
    return grid_x_m, grid_y_m, mask, origin_x_m, origin_y_m


def _values(
    value: float | np.ndarray,
    shape: tuple[int, int],
    *,
    name: str,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return np.full(shape, float(array), dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return array.copy()


def _evidence(
    domain: SpatialInferenceDomain,
    *,
    posterior: float | np.ndarray = 0.5,
    sampling_confidence: float | np.ndarray = 0.25,
    direct_coverage: float | np.ndarray = 1.0,
    input_digest: str = _INPUT_DIGEST,
) -> SpatialMetalPosterior:
    _, _, mask, origin_x_m, origin_y_m = _grid(domain)
    shape = mask.shape
    posterior_array = _values(posterior, shape, name="posterior")
    sampling_array = _values(
        sampling_confidence,
        shape,
        name="sampling_confidence",
    )
    coverage_array = _values(direct_coverage, shape, name="direct_coverage")
    posterior_array = np.where(mask, posterior_array, np.nan)
    sampling_array = np.where(mask, sampling_array, 0.0)
    coverage_array = np.where(mask, coverage_array, 0.0)
    directly_observed = mask & (coverage_array > 0.0)
    direct_probability = np.where(directly_observed, posterior_array, np.nan)
    direct_strength = np.where(directly_observed, 1.0, np.nan)
    orientation = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
    orientation[directly_observed] = 0.0
    return SpatialMetalPosterior(
        origin_x_m=origin_x_m,
        origin_y_m=origin_y_m,
        cell_size_m=domain.cell_size_m,
        domain_mask=mask,
        posterior_mean=posterior_array,
        flood_support=np.where(mask, 1.0, 0.0),
        sampling_confidence=sampling_array,
        classification_confidence=np.where(
            mask,
            np.abs(2.0 * posterior_array - 1.0),
            0.0,
        ),
        direct_coverage=coverage_array,
        direct_metal_probability=direct_probability,
        direct_boundary_strength=direct_strength,
        direct_orientation_tensor=orientation,
        levels=CarrierLevels(vacuum=0.0, bulk=1.0),
        length_scale_m=2.0 * domain.cell_size_m,
        prior_precision=0.1,
        input_count=1,
        exclusions=(),
        input_digest=input_digest,
    )


def _arc(spec: _ArcSpec, vertex_ids: tuple[int, int]) -> BoundaryArc:
    points = np.asarray(spec.points_m, dtype=np.float64)
    displacements = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(displacements, axis=1)
    if points.ndim != 2 or points.shape[1:] != (2,) or np.any(segment_lengths <= 0.0):
        raise ValueError("an analytic arc needs at least two distinct two-dimensional points")
    segment_tangents = displacements / segment_lengths[:, None]
    closed = np.array_equal(points[0], points[-1])
    tangents = np.vstack(
        (segment_tangents, segment_tangents[0] if closed else segment_tangents[-1])
    )
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    support = _values(spec.support, (len(points),), name="support")
    direct_fraction = _values(
        spec.direct_fraction,
        (len(points),),
        name="direct_fraction",
    )
    return BoundaryArc(
        vertex_ids=vertex_ids,
        points_m=points,
        tangents=tangents,
        vacuum_to_metal_normals=normals,
        support=support,
        direct_fraction=direct_fraction,
        status=spec.status,
    )


def _closed_box_m(
    center_m: tuple[float, float],
    *,
    half_width_m: float = 8.0 * _UM,
    half_height_m: float = 6.0 * _UM,
) -> np.ndarray:
    """Return a canonical CCW closed contour, like a flood-only metal island."""
    center_x_m, center_y_m = center_m
    return np.array(
        (
            (center_x_m - half_width_m, center_y_m - half_height_m),
            (center_x_m + half_width_m, center_y_m - half_height_m),
            (center_x_m + half_width_m, center_y_m + half_height_m),
            (center_x_m - half_width_m, center_y_m + half_height_m),
            (center_x_m - half_width_m, center_y_m - half_height_m),
        ),
        dtype=np.float64,
    )


def _frontier_spec(
    *,
    endpoint_m: tuple[float, float],
    domain: SpatialInferenceDomain,
    tangent: tuple[float, float] = (1.0, 0.0),
    evidence_id: str = "frontier",
) -> _ArcSpec:
    tangent_array = np.asarray(tangent, dtype=np.float64)
    tangent_array /= np.linalg.norm(tangent_array)
    endpoint = np.asarray(endpoint_m, dtype=np.float64)
    center = np.array((domain.center_x_m, domain.center_y_m), dtype=np.float64)
    radial = endpoint - center
    projected = float(np.dot(radial, tangent_array))
    discriminant = projected**2 + domain.radius_m**2 - float(np.dot(radial, radial))
    if discriminant < 0.0:
        raise ValueError("frontier endpoint must lie inside the circular domain")
    backward_distance = projected + math.sqrt(discriminant)
    domain_endpoint = endpoint - backward_distance * tangent_array
    return _ArcSpec(
        np.vstack((domain_endpoint, endpoint)),
        start_kind="domain_truncated",
        end_kind="frontier",
        evidence_id=evidence_id,
    )


def _graph(
    specs: Sequence[_ArcSpec] = (),
    *,
    complete: bool = False,
    input_digest: str = _INPUT_DIGEST,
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
    endpoints: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for spec in specs:
        points = np.asarray(spec.points_m, dtype=np.float64)
        first = tuple(float(value) for value in points[0])
        last = tuple(float(value) for value in points[-1])
        endpoints.append((first, last))
        for key, kind in ((first, spec.start_kind), (last, spec.end_kind)):
            positions[key] = np.asarray(key, dtype=np.float64)
            current = kinds.get(key, "ordinary")
            kinds[key] = kind if kind_priority[kind] > kind_priority[current] else current
            evidence_ids.setdefault(key, set()).add(spec.evidence_id)

    ordered_keys = tuple(positions)
    vertex_index = {key: index for index, key in enumerate(ordered_keys)}
    vertices = tuple(
        BoundaryVertex(
            position=StagePosition(x=positions[key][0], y=positions[key][1]),
            position_sigma_m=0.25 * _UM,
            kind=kinds[key],
            evidence_ids=tuple(sorted(evidence_ids[key])),
        )
        for key in ordered_keys
    )
    arcs = tuple(
        _arc(spec, (vertex_index[first], vertex_index[last]))
        for spec, (first, last) in zip(specs, endpoints, strict=True)
    )
    incomplete_reason = None
    if not complete:
        if any(vertex.kind == "ambiguous" for vertex in vertices):
            incomplete_reason = "ambiguous_connectivity"
        elif any(vertex.kind == "frontier" for vertex in vertices) or any(
            arc.status == "frontier" for arc in arcs
        ):
            incomplete_reason = "frontiers_remaining"
        elif any(arc.status == "hypothesized" for arc in arcs):
            incomplete_reason = "hypothesized_arcs"
        else:
            raise ValueError("an incomplete producer-valid graph needs unresolved topology")
    return BoundaryGraph(
        vertices=vertices,
        arcs=arcs,
        input_digest=input_digest,
        config_digest=_CONFIG_DIGEST,
        threshold=0.5,
        complete=complete,
        incomplete_reason=incomplete_reason,
    )


def _main_edge(
    *,
    point_m: tuple[float, float] = (0.0, 0.0),
    tangent: tuple[float, float] = (1.0, 0.0),
    arc_indices: tuple[int, ...] = (0,),
) -> MainEdgeFamily:
    return MainEdgeFamily(
        point_x_m=point_m[0],
        point_y_m=point_m[1],
        tangent_x=tangent[0],
        tangent_y=tangent[1],
        confirmed_length_m=40.0 * _UM,
        arc_indices=arc_indices,
    )


def _model(
    *,
    main_edge: MainEdgeFamily | None = None,
    corners: tuple[BoundaryCorner, ...] = (),
    ambiguous_arc_indices: tuple[int, ...] = (),
    complete: bool = False,
    evidence_gaps: tuple[BoundaryEvidenceGap, ...] = (),
) -> CarrierBoundaryModel:
    return CarrierBoundaryModel(
        main_edge=main_edge,
        corners=corners,
        teeth=(),
        ambiguous_arc_indices=ambiguous_arc_indices,
        analysis_digest=_ANALYSIS_DIGEST,
        complete=complete,
        evidence_gaps=evidence_gaps,
    )


def _resolved_graph_and_model() -> tuple[BoundaryGraph, CarrierBoundaryModel]:
    graph = _graph(
        (
            _ArcSpec(
                _closed_box_m(
                    (0.0, 20.0 * _UM),
                    half_width_m=60.0 * _UM,
                    half_height_m=20.0 * _UM,
                ),
                evidence_id="resolved-body",
            ),
        ),
        complete=True,
    )
    return graph, _model(main_edge=_main_edge(), complete=True)


def _config(
    *,
    field_of_view_m: float = 40.0 * _UM,
    discovery_resolution_m: float = 20.0 * _UM,
    tangent_advance_fraction: float = 0.75,
    normal_bracket_fraction: float = 0.50,
    minimum_graph_corner_turn_rad: float = math.radians(35.0),
    minimum_direct_fraction: float = 0.25,
) -> BoundaryProbeConfig:
    return BoundaryProbeConfig(
        field_of_view_m=field_of_view_m,
        discovery_resolution_m=discovery_resolution_m,
        tangent_advance_fraction=tangent_advance_fraction,
        normal_bracket_fraction=normal_bracket_fraction,
        minimum_graph_corner_turn_rad=minimum_graph_corner_turn_rad,
        minimum_direct_fraction=minimum_direct_fraction,
    )


def _stage_xy(position: StagePosition) -> np.ndarray:
    assert position.x is not None and position.y is not None
    return np.array((position.x, position.y), dtype=np.float64)


def _direct_coverage_at(evidence: SpatialMetalPosterior, point_m: np.ndarray) -> float:
    column = math.floor((float(point_m[0]) - evidence.origin_x_m) / evidence.cell_size_m)
    row = math.floor((float(point_m[1]) - evidence.origin_y_m) / evidence.cell_size_m)
    return float(evidence.direct_coverage[row, column])


def _reason_indices(ranking: BoundaryProbeRanking, reason: str) -> list[int]:
    return [index for index, probe in enumerate(ranking.probes) if probe.reason == reason]


def _probe_fingerprint(probe: ProbeIntent) -> tuple[object, ...]:
    position = _stage_xy(probe.position)
    return (
        probe.reason,
        -1 if probe.source_arc_index is None else probe.source_arc_index,
        float(position[0]),
        float(position[1]),
        probe.target_x_m,
        probe.target_y_m,
        probe.expected_information,
    )


def _rotate_graph(graph: BoundaryGraph, angle_rad: float) -> BoundaryGraph:
    rotation = _rotation(angle_rad)
    kind_priority = {
        "ordinary": 0,
        "corner": 1,
        "frontier": 2,
        "domain_truncated": 3,
        "ambiguous": 4,
    }
    records: list[tuple[BoundaryArc, BoundaryVertex, BoundaryVertex]] = []
    for arc in graph.arcs:
        points = arc.points_m @ rotation.T
        tangents = arc.tangents @ rotation.T
        normals = arc.vacuum_to_metal_normals @ rotation.T
        support = np.asarray(arc.support)
        direct_fraction = np.asarray(arc.direct_fraction)
        if np.array_equal(arc.points_m[0], arc.points_m[-1]):
            canonical = min(
                range(len(points) - 1),
                key=lambda index: tuple(points[index]),
            )
            points = np.vstack((np.roll(points[:-1], -canonical, axis=0), points[canonical]))
            tangents = np.vstack((np.roll(tangents[:-1], -canonical, axis=0), tangents[canonical]))
            normals = np.vstack((np.roll(normals[:-1], -canonical, axis=0), normals[canonical]))
            support = np.concatenate(
                (np.roll(support[:-1], -canonical), support[canonical : canonical + 1])
            )
            direct_fraction = np.concatenate(
                (
                    np.roll(direct_fraction[:-1], -canonical),
                    direct_fraction[canonical : canonical + 1],
                )
            )
        first_source = graph.vertices[arc.vertex_ids[0]]
        last_source = graph.vertices[arc.vertex_ids[1]]
        draft = BoundaryArc(
            vertex_ids=(0, 0),
            points_m=points,
            tangents=tangents,
            vacuum_to_metal_normals=normals,
            support=support,
            direct_fraction=direct_fraction,
            status=arc.status,
        )
        records.append((draft, first_source, last_source))

    positions: dict[tuple[float, float], np.ndarray] = {}
    kinds: dict[tuple[float, float], str] = {}
    sigmas: dict[tuple[float, float], float] = {}
    evidence_ids: dict[tuple[float, float], set[str]] = {}
    endpoints: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for arc, first_source, last_source in records:
        first = tuple(float(value) for value in arc.points_m[0])
        last = tuple(float(value) for value in arc.points_m[-1])
        endpoints.append((first, last))
        for key, source in ((first, first_source), (last, last_source)):
            positions[key] = np.asarray(key)
            current = kinds.get(key, "ordinary")
            kinds[key] = (
                source.kind if kind_priority[source.kind] > kind_priority[current] else current
            )
            sigmas[key] = max(sigmas.get(key, 0.0), source.position_sigma_m)
            evidence_ids.setdefault(key, set()).update(source.evidence_ids)
    ordered_keys = tuple(positions)
    vertex_index = {key: index for index, key in enumerate(ordered_keys)}
    vertices = tuple(
        BoundaryVertex(
            position=StagePosition(x=key[0], y=key[1]),
            position_sigma_m=sigmas[key],
            kind=kinds[key],
            evidence_ids=tuple(sorted(evidence_ids[key])),
        )
        for key in ordered_keys
    )
    arcs = tuple(
        BoundaryArc(
            vertex_ids=(vertex_index[first], vertex_index[last]),
            points_m=arc.points_m,
            tangents=arc.tangents,
            vacuum_to_metal_normals=arc.vacuum_to_metal_normals,
            support=arc.support,
            direct_fraction=arc.direct_fraction,
            status=arc.status,
        )
        for (arc, _, _), (first, last) in zip(records, endpoints, strict=True)
    )
    return BoundaryGraph(
        vertices=vertices,
        arcs=arcs,
        input_digest=graph.input_digest,
        config_digest=graph.config_digest,
        threshold=graph.threshold,
        complete=graph.complete,
        incomplete_reason=graph.incomplete_reason,
    )


def _rotate_model(model: CarrierBoundaryModel, angle_rad: float) -> CarrierBoundaryModel:
    rotation = _rotation(angle_rad)
    main = model.main_edge
    rotated_main = None
    if main is not None:
        point = np.array((main.point_x_m, main.point_y_m)) @ rotation.T
        tangent = np.array((main.tangent_x, main.tangent_y)) @ rotation.T
        rotated_main = MainEdgeFamily(
            point_x_m=float(point[0]),
            point_y_m=float(point[1]),
            tangent_x=float(tangent[0]),
            tangent_y=float(tangent[1]),
            confirmed_length_m=main.confirmed_length_m,
            arc_indices=main.arc_indices,
        )
    rotated_corners = tuple(
        BoundaryCorner(
            position=StagePosition(
                x=_rotated_xy(
                    float(corner.position.x),
                    float(corner.position.y),
                    angle_rad,
                )[0],
                y=_rotated_xy(
                    float(corner.position.x),
                    float(corner.position.y),
                    angle_rad,
                )[1],
            ),
            arc_index=corner.arc_index,
            point_index=corner.point_index,
            signed_turn_rad=corner.signed_turn_rad,
            persistent_scales_m=corner.persistent_scales_m,
        )
        for corner in model.corners
    )
    rotated_gaps = tuple(
        BoundaryEvidenceGap(
            position=StagePosition(
                x=_rotated_xy(float(gap.position.x), float(gap.position.y), angle_rad)[0],
                y=_rotated_xy(float(gap.position.x), float(gap.position.y), angle_rad)[1],
            ),
            arc_index=gap.arc_index,
            point_index=gap.point_index,
            kind=gap.kind,
            direct_fraction=gap.direct_fraction,
        )
        for gap in model.evidence_gaps
    )
    return CarrierBoundaryModel(
        main_edge=rotated_main,
        corners=rotated_corners,
        teeth=(),
        ambiguous_arc_indices=model.ambiguous_arc_indices,
        analysis_digest=model.analysis_digest,
        complete=model.complete,
        evidence_gaps=rotated_gaps,
    )


def test_public_contract_signature_exports_and_import_allowlist() -> None:
    module = importlib.import_module("autoacem.analysis.boundary_policy")
    assert tuple(inspect.signature(rank_boundary_probes).parameters) == (
        "evidence",
        "graph",
        "model",
        "domain",
        "current_stage",
        "config",
    )
    assert [field.name for field in dataclasses.fields(BoundaryProbeConfig)] == [
        "field_of_view_m",
        "discovery_resolution_m",
        "minimum_direct_fraction",
        "tangent_advance_fraction",
        "normal_bracket_fraction",
        "minimum_graph_corner_turn_rad",
    ]
    assert [field.name for field in dataclasses.fields(ProbeIntent)] == [
        "position",
        "reason",
        "target_x_m",
        "target_y_m",
        "expected_information",
        "source_arc_index",
    ]
    assert [field.name for field in dataclasses.fields(BoundaryProbeRanking)] == [
        "probes",
        "complete",
        "incomplete_reason",
        "unresolved_inradius_upper_bound_m",
    ]
    for public_value in (
        BoundaryProbeConfig,
        ProbeIntent,
        BoundaryProbeRanking,
        rank_boundary_probes,
    ):
        assert getattr(analysis, public_value.__name__) is public_value
        assert public_value.__name__ in analysis.__all__

    forbidden_fragments = (
        "park",
        "theta",
        "truth",
        "profile",
        "nominal",
        "pitch",
        "halfgridsample",
        "gridprofile",
        "surveycontract",
        "motionpolicy",
        "strategy",
    )
    public_fields = {
        field.name.lower()
        for public_type in (BoundaryProbeConfig, ProbeIntent, BoundaryProbeRanking)
        for field in dataclasses.fields(public_type)
    }
    source_path = Path(inspect.getsourcefile(module) or "")
    assert source_path.name == "boundary_policy.py"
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
        "autoacem.analysis.carrier_topology",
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
        ), f"forbidden boundary-policy import: {imported}"


def test_public_dataclasses_are_frozen_and_probe_config_rejects_invalid_values() -> None:
    for public_type in (BoundaryProbeConfig, ProbeIntent, BoundaryProbeRanking):
        assert public_type.__dataclass_params__.frozen

    config = _config()
    intent = ProbeIntent(
        position=StagePosition(x=1.0 * _UM, y=2.0 * _UM),
        reason="frontier",
        target_x_m=1.0 * _UM,
        target_y_m=2.0 * _UM,
        expected_information=0.5,
        source_arc_index=0,
    )
    ranking = BoundaryProbeRanking(
        probes=(intent,),
        complete=False,
        incomplete_reason="frontiers_remaining",
        unresolved_inradius_upper_bound_m=3.0 * _UM,
    )
    for instance, field_name, replacement in (
        (config, "field_of_view_m", 2.0 * config.field_of_view_m),
        (intent, "expected_information", 0.1),
        (ranking, "complete", True),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, field_name, replacement)

    for field_name in ("field_of_view_m", "discovery_resolution_m"):
        for invalid in (0.0, -_UM, True, math.nan, math.inf):
            values = {
                "field_of_view_m": 40.0 * _UM,
                "discovery_resolution_m": 20.0 * _UM,
            }
            values[field_name] = invalid
            with pytest.raises((TypeError, ValueError)):
                BoundaryProbeConfig(**values)

    for field_name in ("tangent_advance_fraction", "normal_bracket_fraction"):
        for invalid in (0.0, -0.1, 1.01, True, math.nan, math.inf):
            with pytest.raises((TypeError, ValueError)):
                BoundaryProbeConfig(
                    field_of_view_m=40.0 * _UM,
                    discovery_resolution_m=20.0 * _UM,
                    **{field_name: invalid},
                )
        endpoint = BoundaryProbeConfig(
            field_of_view_m=40.0 * _UM,
            discovery_resolution_m=20.0 * _UM,
            **{field_name: 1.0},
        )
        assert getattr(endpoint, field_name) == 1.0

    for invalid in (-0.1, 1.01, True, math.nan, math.inf):
        with pytest.raises((TypeError, ValueError)):
            BoundaryProbeConfig(
                field_of_view_m=40.0 * _UM,
                discovery_resolution_m=20.0 * _UM,
                minimum_direct_fraction=invalid,
            )
    for endpoint_value in (0.0, 1.0):
        endpoint = BoundaryProbeConfig(
            field_of_view_m=40.0 * _UM,
            discovery_resolution_m=20.0 * _UM,
            minimum_direct_fraction=endpoint_value,
        )
        assert endpoint.minimum_direct_fraction == endpoint_value

    for invalid in (0.0, -0.1, math.pi, math.pi + 0.1, True, math.nan, math.inf):
        with pytest.raises((TypeError, ValueError)):
            BoundaryProbeConfig(
                field_of_view_m=40.0 * _UM,
                discovery_resolution_m=20.0 * _UM,
                minimum_graph_corner_turn_rad=invalid,
            )


def test_frontier_hypothesis_unknown_priority_is_independent_of_travel() -> None:
    domain = _domain()
    evidence = _evidence(
        domain,
        posterior=0.5,
        sampling_confidence=0.25,
        direct_coverage=0.0,
    )
    graph = _graph(
        (
            _frontier_spec(
                endpoint_m=(-30.0 * _UM, 0.0),
                domain=domain,
            ),
            _ArcSpec(
                _closed_box_m((40.0 * _UM, -10.0 * _UM)),
                status="hypothesized",
                direct_fraction=0.0,
                support=0.25,
            ),
        )
    )
    model = _model(
        main_edge=_main_edge(point_m=(-50.0 * _UM, 0.0), arc_indices=(0,)),
        ambiguous_arc_indices=(0, 1),
    )

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=55.0 * _UM, y=-10.0 * _UM),
        _config(),
    )

    frontier = _reason_indices(ranking, "frontier")
    hypothesis = _reason_indices(ranking, "hypothesis")
    unknown = _reason_indices(ranking, "unknown_region")
    assert frontier and hypothesis and unknown
    assert max(frontier) < min(hypothesis)
    assert max(hypothesis) < min(unknown)
    assert not ranking.complete


def test_fully_covered_evidence_cannot_complete_while_a_graph_frontier_remains() -> None:
    domain = _domain()
    evidence = _evidence(domain, posterior=0.5, direct_coverage=1.0)
    graph = _graph((_frontier_spec(endpoint_m=(0.0, 0.0), domain=domain),))
    model = _model(main_edge=_main_edge(), ambiguous_arc_indices=(0,))
    config = _config(discovery_resolution_m=20.0 * _UM)

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )

    assert not any(probe.reason == "frontier" for probe in ranking.probes)
    assert ranking.unresolved_inradius_upper_bound_m < config.discovery_resolution_m
    assert not ranking.complete
    assert ranking.incomplete_reason is not None


def test_frontier_advance_and_normal_brackets_follow_both_configured_fractions() -> None:
    tangent_angle = math.radians(31.0)
    tangent = np.array((math.cos(tangent_angle), math.sin(tangent_angle)))
    normal = np.array((-tangent[1], tangent[0]))
    endpoint = np.array((-25.0, -15.0)) * _UM
    domain = _domain(radius_m=260.0 * _UM, cell_size_m=5.0 * _UM)
    grid_x_m, grid_y_m, _, _, _ = _grid(domain)
    signed_normal_offset = (grid_x_m - endpoint[0]) * normal[0] + (grid_y_m - endpoint[1]) * normal[
        1
    ]
    straddling_posterior = np.where(signed_normal_offset >= 0.0, 0.9, 0.1)
    graph = _graph(
        (
            _frontier_spec(
                endpoint_m=tuple(endpoint),
                domain=domain,
                tangent=tuple(tangent),
            ),
        )
    )
    model = _model(
        main_edge=_main_edge(
            point_m=tuple(endpoint - 15.0 * _UM * tangent),
            tangent=tuple(tangent),
        ),
        ambiguous_arc_indices=(0,),
    )
    current = StagePosition(x=-100.0 * _UM, y=80.0 * _UM)
    field_of_view_m = 40.0 * _UM

    for advance_fraction in (0.25, 0.80):
        config = _config(
            field_of_view_m=field_of_view_m,
            tangent_advance_fraction=advance_fraction,
            normal_bracket_fraction=0.30,
        )
        ranking = rank_boundary_probes(
            _evidence(
                domain,
                posterior=straddling_posterior,
                direct_coverage=0.0,
            ),
            graph,
            model,
            domain,
            current,
            config,
        )
        frontiers = tuple(probe for probe in ranking.probes if probe.reason == "frontier")
        assert len(frontiers) == 1
        advance_m = min(
            field_of_view_m * advance_fraction,
            max(domain.cell_size_m, field_of_view_m - 2.0 * domain.cell_size_m),
        )
        expected_primary = endpoint + tangent * advance_m
        assert _stage_xy(frontiers[0].position) == pytest.approx(expected_primary, abs=1e-12)

    no_straddle = _evidence(domain, posterior=0.9, direct_coverage=0.0)
    for bracket_fraction in (0.20, 0.45):
        config = _config(
            field_of_view_m=field_of_view_m,
            tangent_advance_fraction=0.40,
            normal_bracket_fraction=bracket_fraction,
        )
        ranking = rank_boundary_probes(
            no_straddle,
            graph,
            model,
            domain,
            current,
            config,
        )
        frontiers = tuple(probe for probe in ranking.probes if probe.reason == "frontier")
        assert len(frontiers) == 3
        advance_m = min(
            field_of_view_m * config.tangent_advance_fraction,
            max(domain.cell_size_m, field_of_view_m - 2.0 * domain.cell_size_m),
        )
        primary = endpoint + tangent * advance_m
        expected_positions = (
            primary,
            primary + normal * field_of_view_m * bracket_fraction,
            primary - normal * field_of_view_m * bracket_fraction,
        )
        unmatched = list(frontiers)
        for expected in expected_positions:
            match_index, match = min(
                enumerate(unmatched),
                key=lambda item: np.linalg.norm(_stage_xy(item[1].position) - expected),
            )
            assert _stage_xy(match.position) == pytest.approx(expected, abs=1e-12)
            unmatched.pop(match_index)
        assert not unmatched


@pytest.mark.parametrize("bridge_status", ("frontier", "hypothesized"))
def test_internal_frontier_bridge_confirms_its_least_supported_point_without_advancing(
    bridge_status: str,
) -> None:
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=10.0 * _UM)
    bridge_points = np.array(((-30.0, 0.0), (-10.0, 0.0), (10.0, 0.0), (30.0, 0.0))) * _UM
    graph = _graph(
        (
            _ArcSpec(np.array(((-90.0, 0.0), (-30.0, 0.0))) * _UM),
            _ArcSpec(
                bridge_points,
                status=bridge_status,
                support=np.array((0.9, 0.6, 0.1, 0.8)),
                direct_fraction=np.array((1.0, 0.8, 0.2, 0.9)),
                evidence_id="internal-frontier-bridge",
            ),
            _ArcSpec(np.array(((30.0, 0.0), (90.0, 0.0))) * _UM),
        )
    )
    evidence = _evidence(domain, posterior=0.5, direct_coverage=0.0)

    ranking = rank_boundary_probes(
        evidence,
        graph,
        _model(main_edge=_main_edge(arc_indices=(0, 2)), ambiguous_arc_indices=(1,)),
        domain,
        StagePosition(x=-120.0 * _UM, y=0.0),
        _config(field_of_view_m=40.0 * _UM),
    )

    frontiers = tuple(probe for probe in ranking.probes if probe.reason == "frontier")
    assert len(frontiers) == 1
    assert frontiers[0].source_arc_index == 1
    assert _stage_xy(frontiers[0].position) == pytest.approx(bridge_points[2], abs=1e-12)


@pytest.mark.parametrize("bridge_status", ("frontier", "hypothesized"))
@pytest.mark.parametrize("direct_coverage", (0.60, 1.0))
def test_internal_bridge_does_not_repeat_a_fully_direct_probe_footprint(
    bridge_status: str,
    direct_coverage: float,
) -> None:
    """A confirmation probe must add spatial evidence instead of resampling a closed tile."""
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=10.0 * _UM)
    bridge_points = np.array(((-30.0, 0.0), (-10.0, 0.0), (10.0, 0.0), (30.0, 0.0))) * _UM
    graph = _graph(
        (
            _ArcSpec(np.array(((-90.0, 0.0), (-30.0, 0.0))) * _UM),
            _ArcSpec(
                bridge_points,
                status=bridge_status,
                support=np.array((0.9, 0.6, 0.1, 0.8)),
                direct_fraction=np.array((1.0, 0.8, 0.2, 0.9)),
                evidence_id="covered-internal-frontier-bridge",
            ),
            _ArcSpec(np.array(((30.0, 0.0), (90.0, 0.0))) * _UM),
        )
    )
    evidence = _evidence(domain, posterior=0.5, direct_coverage=direct_coverage)

    ranking = rank_boundary_probes(
        evidence,
        graph,
        _model(main_edge=_main_edge(arc_indices=(0, 2)), ambiguous_arc_indices=(1,)),
        domain,
        StagePosition(x=-120.0 * _UM, y=0.0),
        _config(field_of_view_m=40.0 * _UM, minimum_direct_fraction=0.60),
    )

    assert not any(
        probe.reason == "frontier" and probe.source_arc_index == 1 for probe in ranking.probes
    )


@pytest.mark.parametrize("bridge_status", ("frontier", "hypothesized"))
def test_internal_bridge_reprobes_footprint_below_graph_direct_threshold(
    bridge_status: str,
) -> None:
    """Touching a connector is not enough when its graph support is still below threshold."""
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=10.0 * _UM)
    bridge_points = np.array(((-30.0, 0.0), (-10.0, 0.0), (10.0, 0.0), (30.0, 0.0))) * _UM
    graph = _graph(
        (
            _ArcSpec(np.array(((-90.0, 0.0), (-30.0, 0.0))) * _UM),
            _ArcSpec(
                bridge_points,
                status=bridge_status,
                support=np.array((0.9, 0.6, 0.1, 0.8)),
                direct_fraction=np.array((1.0, 0.8, 0.54, 0.9)),
                evidence_id="partially-supported-internal-bridge",
            ),
            _ArcSpec(np.array(((30.0, 0.0), (90.0, 0.0))) * _UM),
        )
    )
    evidence = _evidence(domain, posterior=0.5, direct_coverage=0.54)

    ranking = rank_boundary_probes(
        evidence,
        graph,
        _model(main_edge=_main_edge(arc_indices=(0, 2)), ambiguous_arc_indices=(1,)),
        domain,
        StagePosition(x=-120.0 * _UM, y=0.0),
        _config(field_of_view_m=40.0 * _UM, minimum_direct_fraction=0.60),
    )

    bridge_probes = tuple(
        probe
        for probe in ranking.probes
        if probe.reason == "frontier" and probe.source_arc_index == 1
    )
    assert len(bridge_probes) == 1
    assert _stage_xy(bridge_probes[0].position) == pytest.approx(
        bridge_points[2],
        abs=1e-12,
    )


def test_only_degree_one_frontier_endpoint_advances_along_its_outward_tangent() -> None:
    domain = _domain(radius_m=200.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(np.array(((-120.0, 0.0), (-30.0, 0.0))) * _UM),
            _ArcSpec(
                np.array(((-30.0, 0.0), (20.0, 0.0))) * _UM,
                status="frontier",
                end_kind="frontier",
                evidence_id="open-frontier-tail",
            ),
        )
    )
    grid_x_m, grid_y_m, _, _, _ = _grid(domain)
    del grid_x_m
    evidence = _evidence(
        domain,
        posterior=np.where(grid_y_m >= 0.0, 0.9, 0.1),
        direct_coverage=0.0,
    )
    config = _config(field_of_view_m=40.0 * _UM, tangent_advance_fraction=0.75)

    ranking = rank_boundary_probes(
        evidence,
        graph,
        _model(main_edge=_main_edge(arc_indices=(0, 1)), ambiguous_arc_indices=(1,)),
        domain,
        StagePosition(x=-150.0 * _UM, y=0.0),
        config,
    )

    frontiers = tuple(probe for probe in ranking.probes if probe.reason == "frontier")
    assert len(frontiers) == 1
    expected = np.array((20.0 * _UM, 0.0)) + np.array((1.0, 0.0)) * min(
        config.tangent_advance_fraction * config.field_of_view_m,
        max(domain.cell_size_m, config.field_of_view_m - 2.0 * domain.cell_size_m),
    )
    assert _stage_xy(frontiers[0].position) == pytest.approx(expected, abs=1e-12)


def test_frontier_advance_preserves_two_cell_overlap_when_feasible() -> None:
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=7.8125 * _UM)
    evidence = _evidence(domain, posterior=0.5, direct_coverage=0.0)
    endpoint = np.array((0.0, 0.0))
    graph = _graph((_frontier_spec(endpoint_m=tuple(endpoint), domain=domain),))
    config = _config(field_of_view_m=22.4 * _UM, tangent_advance_fraction=0.75)

    ranking = rank_boundary_probes(
        evidence,
        graph,
        _model(main_edge=_main_edge(), ambiguous_arc_indices=(0,)),
        domain,
        StagePosition(x=-80.0 * _UM, y=0.0),
        config,
    )

    frontiers = tuple(probe for probe in ranking.probes if probe.reason == "frontier")
    assert frontiers
    advance_m = float(_stage_xy(frontiers[0].position)[0] - endpoint[0])
    assert advance_m <= config.tangent_advance_fraction * config.field_of_view_m + 1e-15
    assert config.field_of_view_m - advance_m >= 2.0 * domain.cell_size_m - 1e-15
    assert advance_m == pytest.approx(
        config.field_of_view_m - 2.0 * domain.cell_size_m,
        abs=1e-15,
    )


def test_covered_open_frontier_primary_is_not_repeated_and_brackets_are_unobserved() -> None:
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=10.0 * _UM)
    _, _, mask, origin_x_m, origin_y_m = _grid(domain)
    coverage = np.zeros(mask.shape, dtype=np.float64)
    endpoint = np.array((0.0, 0.0))
    config = _config(field_of_view_m=40.0 * _UM, tangent_advance_fraction=0.75)
    advance_m = min(
        config.tangent_advance_fraction * config.field_of_view_m,
        max(domain.cell_size_m, config.field_of_view_m - 2.0 * domain.cell_size_m),
    )
    primary = endpoint + np.array((advance_m, 0.0))
    primary_column = math.floor((primary[0] - origin_x_m) / domain.cell_size_m)
    primary_row = math.floor((primary[1] - origin_y_m) / domain.cell_size_m)
    coverage[primary_row, primary_column] = 1.0
    evidence = _evidence(domain, posterior=0.9, direct_coverage=coverage)

    ranking = rank_boundary_probes(
        evidence,
        _graph((_frontier_spec(endpoint_m=tuple(endpoint), domain=domain),)),
        _model(main_edge=_main_edge(), ambiguous_arc_indices=(0,)),
        domain,
        StagePosition(x=-80.0 * _UM, y=0.0),
        config,
    )

    frontiers = tuple(probe for probe in ranking.probes if probe.reason == "frontier")
    assert len(frontiers) == 2
    assert all(
        np.linalg.norm(_stage_xy(probe.position) - primary) > 0.5 * domain.cell_size_m
        for probe in frontiers
    )
    assert all(
        _direct_coverage_at(evidence, _stage_xy(probe.position)) == 0.0 for probe in frontiers
    )


def test_hypothesis_information_formula_and_direct_coverage_exclusion() -> None:
    domain = _domain()
    grid_x_m, grid_y_m, mask, _, _ = _grid(domain)
    graph = _graph(
        (
            _ArcSpec(
                _closed_box_m((-55.0 * _UM, 0.0)),
                status="hypothesized",
                direct_fraction=0.0,
                support=0.93,
                evidence_id="left-hypothesis",
            ),
            _ArcSpec(
                _closed_box_m((55.0 * _UM, 0.0)),
                status="hypothesized",
                direct_fraction=0.0,
                support=0.11,
                evidence_id="right-hypothesis",
            ),
        )
    )
    model = _model(ambiguous_arc_indices=(0, 1))
    posterior = np.where(grid_x_m < 0.0, 0.65, 0.55)
    sampling = np.where(grid_x_m < 0.0, 0.20, 0.65)
    left_zone = (np.abs(grid_x_m + 55.0 * _UM) <= 20.0 * _UM) & (np.abs(grid_y_m) <= 20.0 * _UM)
    right_zone = (np.abs(grid_x_m - 55.0 * _UM) <= 20.0 * _UM) & (np.abs(grid_y_m) <= 20.0 * _UM)
    locally_uncovered = mask.astype(np.float64)
    locally_uncovered[left_zone | right_zone] = 0.0
    uncovered = _evidence(
        domain,
        posterior=posterior,
        sampling_confidence=sampling,
        direct_coverage=locally_uncovered,
    )

    ranking = rank_boundary_probes(
        uncovered,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(),
    )
    hypotheses = tuple(probe for probe in ranking.probes if probe.reason == "hypothesis")
    assert hypotheses
    expected_by_source = {
        0: (1.0 - abs(2.0 * 0.65 - 1.0)) * (1.0 - 0.20),
        1: (1.0 - abs(2.0 * 0.55 - 1.0)) * (1.0 - 0.65),
    }
    assert {probe.source_arc_index for probe in hypotheses} == {0, 1}
    for probe in hypotheses:
        assert probe.expected_information == pytest.approx(
            expected_by_source[probe.source_arc_index]
        )

    left_covered = locally_uncovered.copy()
    left_covered[left_zone] = 1.0
    left_covered_ranking = rank_boundary_probes(
        _evidence(
            domain,
            posterior=posterior,
            sampling_confidence=sampling,
            direct_coverage=left_covered,
        ),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(),
    )
    assert {
        probe.source_arc_index
        for probe in left_covered_ranking.probes
        if probe.reason == "hypothesis"
    } == {1}

    right_covered = locally_uncovered.copy()
    right_covered[right_zone] = 1.0
    right_covered_ranking = rank_boundary_probes(
        _evidence(
            domain,
            posterior=posterior,
            sampling_confidence=sampling,
            direct_coverage=right_covered,
        ),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(),
    )
    assert {
        probe.source_arc_index
        for probe in right_covered_ranking.probes
        if probe.reason == "hypothesis"
    } == {0}


def test_sharp_ambiguous_corner_emits_one_fov_bounded_four_point_cross() -> None:
    angle_rad = math.radians(27.0)
    tangent = np.array((math.cos(angle_rad), math.sin(angle_rad)))
    normal = np.array((-tangent[1], tangent[0]))
    center = np.array((-20.0, 10.0)) * _UM
    domain = _domain(radius_m=240.0 * _UM)
    grid_x_m, grid_y_m, mask, _, _ = _grid(domain)
    coverage = mask.astype(np.float64)
    hypothesis_zone = (np.abs(grid_x_m - 90.0 * _UM) <= 20.0 * _UM) & (
        np.abs(grid_y_m + 60.0 * _UM) <= 20.0 * _UM
    )
    unknown_zone = (np.abs(grid_x_m + 100.0 * _UM) <= 25.0 * _UM) & (
        np.abs(grid_y_m - 90.0 * _UM) <= 25.0 * _UM
    )
    coverage[hypothesis_zone | unknown_zone] = 0.0
    for axis in (tangent, normal):
        for direction in (-1.0, 1.0):
            arm = center + direction * 25.0 * _UM * axis
            arm_cell = np.hypot(grid_x_m - arm[0], grid_y_m - arm[1]) <= domain.cell_size_m
            coverage[arm_cell] = 0.0
    evidence = _evidence(domain, posterior=0.5, direct_coverage=coverage)
    graph = _graph(
        (
            _ArcSpec(
                np.vstack((center - 30.0 * _UM * tangent, center)),
                end_kind="ambiguous",
                evidence_id="incoming-corner",
            ),
            _ArcSpec(
                np.vstack(
                    (
                        center,
                        center + 30.0 * _UM * normal,
                        center - 30.0 * _UM * tangent,
                    )
                ),
                start_kind="ambiguous",
                evidence_id="outgoing-corner",
            ),
            _ArcSpec(
                _closed_box_m((90.0 * _UM, -60.0 * _UM)),
                status="hypothesized",
                support=0.17,
                direct_fraction=0.0,
                evidence_id="corner-priority-hypothesis",
            ),
        )
    )
    corner = BoundaryCorner(
        position=StagePosition(x=float(center[0]), y=float(center[1])),
        arc_index=0,
        point_index=1,
        signed_turn_rad=math.pi / 2.0,
        persistent_scales_m=(10.0 * _UM, 20.0 * _UM),
    )
    model = _model(
        main_edge=_main_edge(
            point_m=tuple(center - 15.0 * _UM * tangent),
            tangent=tuple(tangent),
            arc_indices=(0,),
        ),
        corners=(corner,),
        ambiguous_arc_indices=(0, 1, 2),
    )
    config = _config(field_of_view_m=50.0 * _UM)

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=80.0 * _UM, y=80.0 * _UM),
        config,
    )

    corner_probes = tuple(probe for probe in ranking.probes if probe.reason == "corner")
    assert len(corner_probes) == 4
    offsets = np.array([_stage_xy(probe.position) - center for probe in corner_probes])
    lengths = np.linalg.norm(offsets, axis=1)
    assert np.all(lengths > 0.0)
    assert np.max(lengths) <= config.field_of_view_m + 1e-15
    assert np.linalg.norm(np.sum(offsets, axis=0)) <= 1e-12
    for offset in offsets:
        assert np.min(np.linalg.norm(offsets + offset, axis=1)) <= 1e-12
    axes: list[np.ndarray] = []
    for offset in offsets:
        direction = offset / np.linalg.norm(offset)
        if not any(abs(float(np.dot(direction, axis))) > 1.0 - 1e-9 for axis in axes):
            axes.append(direction)
    assert len(axes) == 2
    assert abs(float(np.dot(axes[0], axes[1]))) <= 1e-9

    corner_indices = _reason_indices(ranking, "corner")
    hypothesis_indices = _reason_indices(ranking, "hypothesis")
    unknown_indices = _reason_indices(ranking, "unknown_region")
    assert corner_indices and hypothesis_indices and unknown_indices
    assert max(corner_indices) < min(hypothesis_indices)
    assert max(hypothesis_indices) < min(unknown_indices)

    fully_uncovered = _evidence(domain, posterior=0.5, direct_coverage=0.0)
    baseline_cross = tuple(
        probe
        for probe in rank_boundary_probes(
            fully_uncovered,
            graph,
            model,
            domain,
            StagePosition(x=100.0 * _UM, y=100.0 * _UM),
            config,
        ).probes
        if probe.reason == "corner"
    )
    covariance_angle = math.radians(13.0)
    rotated_cross = tuple(
        probe
        for probe in rank_boundary_probes(
            _evidence(domain, posterior=0.5, direct_coverage=0.0),
            _rotate_graph(graph, covariance_angle),
            _rotate_model(model, covariance_angle),
            domain,
            StagePosition(
                x=_rotated_xy(100.0 * _UM, 100.0 * _UM, covariance_angle)[0],
                y=_rotated_xy(100.0 * _UM, 100.0 * _UM, covariance_angle)[1],
            ),
            config,
        ).probes
        if probe.reason == "corner"
    )
    assert len(baseline_cross) == len(rotated_cross) == 4
    unmatched = list(rotated_cross)
    rotation = _rotation(covariance_angle)
    for probe in baseline_cross:
        expected_position = _stage_xy(probe.position) @ rotation.T
        match_index, match = min(
            enumerate(unmatched),
            key=lambda item: np.linalg.norm(_stage_xy(item[1].position) - expected_position),
        )
        assert _stage_xy(match.position) == pytest.approx(expected_position, abs=1e-12)
        assert np.array((match.target_x_m, match.target_y_m)) == pytest.approx(
            np.array((probe.target_x_m, probe.target_y_m)) @ rotation.T,
            abs=1e-12,
        )
        assert match.expected_information == pytest.approx(probe.expected_information)
        unmatched.pop(match_index)


def test_graph_incidence_sharp_turn_emits_corner_cross_without_topology_corners() -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=10.0 * _UM)
    center = np.array((15.0, -20.0)) * _UM
    graph = _graph(
        (
            _ArcSpec(
                np.vstack((center + np.array((-60.0, 0.0)) * _UM, center)),
                evidence_id="sharp-turn-incoming",
            ),
            _ArcSpec(
                np.vstack((center, center + np.array((0.0, 60.0)) * _UM)),
                status="frontier",
                end_kind="frontier",
                evidence_id="sharp-turn-outgoing",
            ),
        )
    )
    evidence = _evidence(domain, posterior=0.5, direct_coverage=0.0)
    model = _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(1,))
    config = _config(field_of_view_m=40.0 * _UM, normal_bracket_fraction=0.5)

    baseline = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=-100.0 * _UM, y=-100.0 * _UM),
        config,
    )
    baseline_corners = tuple(probe for probe in baseline.probes if probe.reason == "corner")
    assert len(baseline_corners) == 4
    assert model.corners == ()

    angle_rad = math.radians(13.0)
    rotated = rank_boundary_probes(
        evidence,
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=-100.0 * _UM, y=-100.0 * _UM),
        config,
    )
    rotated_corners = tuple(probe for probe in rotated.probes if probe.reason == "corner")
    assert len(rotated_corners) == 4
    rotation = _rotation(angle_rad)
    unmatched = list(rotated_corners)
    for probe in baseline_corners:
        expected = _stage_xy(probe.position) @ rotation.T
        match_index, match = min(
            enumerate(unmatched),
            key=lambda item: np.linalg.norm(_stage_xy(item[1].position) - expected),
        )
        assert _stage_xy(match.position) == pytest.approx(expected, abs=1e-12)
        unmatched.pop(match_index)
    assert not unmatched

    covered = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=1.0),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )
    assert not _reason_indices(covered, "corner")


def test_graph_corner_cross_arms_survive_half_cell_candidate_deduplication() -> None:
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=10.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(np.array(((-50.0, 0.0), (0.0, 0.0))) * _UM),
            _ArcSpec(
                np.array(((0.0, 0.0), (0.0, 50.0))) * _UM,
                status="frontier",
                end_kind="frontier",
            ),
        )
    )
    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        _model(ambiguous_arc_indices=(1,)),
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=40.0 * _UM, normal_bracket_fraction=0.05),
    )

    corners = tuple(probe for probe in ranking.probes if probe.reason == "corner")
    assert len(corners) == 4
    assert len({(probe.target_x_m, probe.target_y_m) for probe in corners}) == 4


def test_graph_corner_turn_threshold_is_caller_configured() -> None:
    domain = _domain(radius_m=200.0 * _UM, cell_size_m=10.0 * _UM)
    turn_rad = math.radians(45.0)
    outgoing = np.array((math.cos(turn_rad), math.sin(turn_rad)))
    center = np.array((0.0, 0.0))
    graph = _graph(
        (
            _ArcSpec(np.array(((-60.0, 0.0), (0.0, 0.0))) * _UM),
            _ArcSpec(
                np.vstack((center, center + 60.0 * _UM * outgoing)),
                status="frontier",
                end_kind="frontier",
            ),
        )
    )
    evidence = _evidence(domain, posterior=0.5, direct_coverage=0.0)
    model = _model(ambiguous_arc_indices=(1,))

    permissive = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(minimum_graph_corner_turn_rad=math.radians(30.0)),
    )
    conservative = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(minimum_graph_corner_turn_rad=math.radians(60.0)),
    )

    assert len(_reason_indices(permissive, "corner")) == 4
    assert not _reason_indices(conservative, "corner")


def test_internal_bridge_and_corner_confirmation_rank_before_open_continuation() -> None:
    domain = _domain(radius_m=240.0 * _UM, cell_size_m=10.0 * _UM)
    bridge_center = np.array((-40.0, -60.0)) * _UM
    corner_center = np.array((50.0, 0.0)) * _UM
    graph = _graph(
        (
            _ArcSpec(np.array(((-100.0, -60.0), (-60.0, -60.0))) * _UM),
            _ArcSpec(
                np.array(((-60.0, -60.0), (-40.0, -60.0), (-20.0, -60.0))) * _UM,
                status="frontier",
                support=np.array((0.9, 0.1, 0.8)),
                direct_fraction=np.array((1.0, 0.2, 0.9)),
            ),
            _ArcSpec(np.array(((-20.0, -60.0), (0.0, -60.0))) * _UM),
            _ArcSpec(np.array(((20.0, 0.0), (50.0, 0.0))) * _UM),
            _ArcSpec(
                np.array(((50.0, 0.0), (50.0, 50.0))) * _UM,
                status="frontier",
                end_kind="frontier",
            ),
        )
    )
    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        _model(main_edge=_main_edge(arc_indices=(0, 2, 3)), ambiguous_arc_indices=(1, 4)),
        domain,
        StagePosition(x=50.0 * _UM, y=150.0 * _UM),
        _config(),
    )

    bridge_index = next(
        index
        for index, probe in enumerate(ranking.probes)
        if probe.reason == "frontier"
        and probe.source_arc_index == 1
        and _stage_xy(probe.position) == pytest.approx(bridge_center, abs=1e-12)
    )
    corner_indices = [
        index for index, probe in enumerate(ranking.probes) if probe.reason == "corner"
    ]
    open_indices = [
        index
        for index, probe in enumerate(ranking.probes)
        if probe.reason == "frontier" and probe.source_arc_index == 4
    ]
    assert corner_indices and open_indices
    assert bridge_index < min(corner_indices) < min(open_indices)
    assert all(
        np.linalg.norm(_stage_xy(ranking.probes[index].position) - corner_center)
        <= _config().field_of_view_m
        for index in corner_indices
    )


@pytest.mark.parametrize("angle_deg", (0.0, 30.0, 91.0))
def test_long_confirmed_morphology_ambiguity_is_checked_before_open_continuation(
    angle_deg: float,
) -> None:
    """A rotated unresolved excursion is evidence work, not a reason to walk past it."""
    domain = _domain(radius_m=260.0 * _UM, cell_size_m=5.0 * _UM)
    deficit = np.array((20.0, 55.0)) * _UM
    graph = _graph(
        (
            _ArcSpec(np.array(((-150.0, 0.0), (-70.0, 0.0))) * _UM),
            _ArcSpec(
                np.array(
                    (
                        (-20.0, 0.0),
                        (-5.0, 35.0),
                        (20.0, 55.0),
                        (45.0, 35.0),
                        (60.0, 0.0),
                    )
                )
                * _UM,
                status="confirmed",
                start_kind="frontier",
                end_kind="frontier",
                direct_fraction=np.array((0.9, 0.7, 0.1, 0.7, 0.9)),
                support=np.array((0.8, 0.7, 0.2, 0.7, 0.8)),
                evidence_id="unresolved-morphology",
            ),
            _ArcSpec(
                np.array(((80.0, 0.0), (120.0, 0.0))) * _UM,
                status="frontier",
                end_kind="frontier",
                evidence_id="open-continuation",
            ),
        )
    )
    model = _model(
        main_edge=_main_edge(point_m=(-110.0 * _UM, 0.0), arc_indices=(0, 1)),
        ambiguous_arc_indices=(0, 1, 2),
    )
    angle_rad = math.radians(angle_deg)
    rotated_deficit = deficit @ _rotation(angle_rad).T

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=0.0, y=-180.0 * _UM),
        _config(field_of_view_m=22.4 * _UM, minimum_direct_fraction=0.60),
    )

    assert ranking.probes
    confirmation = ranking.probes[0]
    assert confirmation.reason == "corner"
    assert confirmation.source_arc_index == 1
    assert _stage_xy(confirmation.position) == pytest.approx(rotated_deficit, abs=1e-12)


def test_fully_supported_morphology_ambiguity_is_not_resampled() -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(np.array(((-160.0, 0.0), (-80.0, 0.0))) * _UM),
            _ArcSpec(
                np.array(((-40.0, 0.0), (-20.0, 60.0), (0.0, 90.0), (20.0, 60.0), (40.0, 0.0)))
                * _UM,
                status="confirmed",
                start_kind="frontier",
                end_kind="frontier",
                direct_fraction=np.array((0.9, 0.8, 0.7, 0.8, 0.9)),
                evidence_id="already-supported-morphology",
            ),
        )
    )

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=1.0),
        graph,
        _model(
            main_edge=_main_edge(point_m=(-120.0 * _UM, 0.0), arc_indices=(0, 1)),
            ambiguous_arc_indices=(1,),
        ),
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=22.4 * _UM, minimum_direct_fraction=0.60),
    )

    assert not any(
        probe.reason == "corner" and probe.source_arc_index == 1 for probe in ranking.probes
    )


@pytest.mark.parametrize("angle_deg", (0.0, 30.0, 91.0))
def test_topology_direct_straddle_gap_is_the_first_rotation_covariant_probe(
    angle_deg: float,
) -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-140.0, 0.0), (100.0, 0.0))) * _UM,
                end_kind="frontier",
                evidence_id="carrier-route-with-local-gap",
            ),
        )
    )
    target = np.array((20.0, 4.0)) * _UM
    model = _model(
        main_edge=_main_edge(point_m=(-20.0 * _UM, 0.0), arc_indices=(0,)),
        ambiguous_arc_indices=(0,),
        evidence_gaps=(
            BoundaryEvidenceGap(
                position=StagePosition(x=float(target[0]), y=float(target[1])),
                arc_index=0,
                point_index=17,
                kind="direct_straddle",
                direct_fraction=0.91,
            ),
        ),
    )
    angle_rad = math.radians(angle_deg)
    expected = target @ _rotation(angle_rad).T

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=1.5),
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=-180.0 * _UM, y=-180.0 * _UM),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert ranking.probes
    probe = ranking.probes[0]
    assert probe.reason == "evidence_gap"
    assert probe.source_arc_index == 0
    assert _stage_xy(probe.position) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("angle_deg", (0.0, 13.0, 91.0))
def test_facing_frontier_seam_is_closed_at_its_midpoint_even_when_covered(
    angle_deg: float,
) -> None:
    """Two measured route fragments earn a local closure probe without agreeing normals."""
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    left_endpoint = np.array((-8.0, 0.0)) * _UM
    right_endpoint = np.array((8.0, 0.0)) * _UM
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-180.0, 0.0), (-8.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
                evidence_id="seeded-left-fragment",
            ),
            _ArcSpec(
                np.array(((8.0, 0.0), (180.0, 100.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
                evidence_id="right-fragment-with-different-normal",
            ),
        )
    )
    model = _model(
        main_edge=_main_edge(arc_indices=(0,)),
        ambiguous_arc_indices=(0,),
    )
    angle_rad = math.radians(angle_deg)
    rotated_graph = _rotate_graph(graph, angle_rad)
    rotated_model = _rotate_model(model, angle_rad)
    midpoint = 0.5 * (left_endpoint + right_endpoint) @ _rotation(angle_rad).T
    grid_x_m, grid_y_m, mask, origin_x_m, origin_y_m = _grid(domain)
    rotated_normal = np.array((0.0, 1.0)) @ _rotation(angle_rad).T
    signed_normal = (grid_x_m - midpoint[0]) * rotated_normal[0] + (
        grid_y_m - midpoint[1]
    ) * rotated_normal[1]
    coverage = np.zeros(mask.shape, dtype=np.float64)
    midpoint_column = math.floor((midpoint[0] - origin_x_m) / domain.cell_size_m)
    midpoint_row = math.floor((midpoint[1] - origin_y_m) / domain.cell_size_m)
    coverage[midpoint_row, midpoint_column] = 1.0
    evidence = _evidence(
        domain,
        posterior=np.where(signed_normal >= 0.0, 0.9, 0.1),
        direct_coverage=coverage,
    )

    ranking = rank_boundary_probes(
        evidence,
        rotated_graph,
        rotated_model,
        domain,
        StagePosition(x=150.0 * _UM, y=-120.0 * _UM),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert ranking.probes
    seam = ranking.probes[0]
    assert seam.reason == "frontier"
    assert seam.source_arc_index == 0
    assert _stage_xy(seam.position) == pytest.approx(midpoint, abs=1e-12)
    assert _direct_coverage_at(evidence, midpoint) > 0.0


def test_frontier_seam_rejects_a_fully_covered_probe_footprint() -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-180.0, 0.0), (-8.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.array(((8.0, 0.0), (180.0, 24.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
            ),
        )
    )
    model = _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,))
    config = _config(field_of_view_m=22.4 * _UM)

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=1.0),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )
    assert not any(
        probe.reason == "frontier" and np.linalg.norm(_stage_xy(probe.position)) <= 1e-12
        for probe in ranking.probes
    )


@pytest.mark.parametrize("angle_deg", (0.0, 30.0))
@pytest.mark.parametrize(
    ("direct_coverage", "expects_seam"),
    ((0.59, True), (0.60, False)),
)
def test_frontier_seam_uses_the_graph_direct_support_threshold(
    angle_deg: float,
    direct_coverage: float,
    expects_seam: bool,
) -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-180.0, 0.0), (-8.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.array(((8.0, 0.0), (180.0, 100.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
            ),
        )
    )
    model = _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,))
    angle_rad = math.radians(angle_deg)
    midpoint = np.array((0.0, 0.0)) @ _rotation(angle_rad).T

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=direct_coverage),
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=150.0 * _UM, y=-120.0 * _UM),
        _config(field_of_view_m=22.4 * _UM, minimum_direct_fraction=0.60),
    )

    matching = tuple(
        probe
        for probe in ranking.probes
        if probe.reason == "frontier"
        and np.linalg.norm(_stage_xy(probe.position) - midpoint) <= 1e-12
    )
    assert bool(matching) is expects_seam


def test_frontier_seam_rejects_opposite_metal_sides() -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    left = _ArcSpec(
        np.array(((-180.0, 0.0), (-8.0, 0.0))) * _UM,
        start_kind="domain_truncated",
        end_kind="frontier",
        evidence_id="left-fragment",
    )
    opposite_normal = _ArcSpec(
        np.array(((180.0, 0.0), (8.0, 0.0))) * _UM,
        start_kind="domain_truncated",
        end_kind="frontier",
        evidence_id="opposite-normal-fragment",
    )
    graph = _graph((left, opposite_normal))

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,)),
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert not any(
        probe.reason == "frontier" and np.linalg.norm(_stage_xy(probe.position)) <= 1e-12
        for probe in ranking.probes
    )
    assert not ranking.complete


@pytest.mark.parametrize("angle_deg", (0.0, 13.0))
def test_frontier_seam_requires_normals_on_the_same_chord_half_plane(
    angle_deg: float,
) -> None:
    """Nearby normals may agree with each other while putting metal on opposite seam sides."""
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    left_endpoint = np.array((-8.0, 0.0)) * _UM
    left_outward = np.array(
        (math.cos(math.radians(34.0)), -math.sin(math.radians(34.0))),
    )
    graph = _graph(
        (
            _ArcSpec(
                np.vstack((left_endpoint - 120.0 * _UM * left_outward, left_endpoint)),
                start_kind="domain_truncated",
                end_kind="frontier",
                evidence_id="lower-metal-left",
            ),
            _ArcSpec(
                np.array(((8.0, 0.0), (180.0, 0.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
                evidence_id="upper-metal-right",
            ),
        )
    )
    left_normal = np.array(
        (math.cos(math.radians(-10.0)), math.sin(math.radians(-10.0))),
    )
    right_normal = np.array(
        (math.cos(math.radians(10.0)), math.sin(math.radians(10.0))),
    )
    graph = dataclasses.replace(
        graph,
        arcs=(
            dataclasses.replace(
                graph.arcs[0],
                vacuum_to_metal_normals=np.tile(left_normal, (len(graph.arcs[0].points_m), 1)),
            ),
            dataclasses.replace(
                graph.arcs[1],
                vacuum_to_metal_normals=np.tile(right_normal, (len(graph.arcs[1].points_m), 1)),
            ),
        ),
    )
    angle_rad = math.radians(angle_deg)
    graph = _rotate_graph(graph, angle_rad)
    model = _rotate_model(
        _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,)),
        angle_rad,
    )
    midpoint = np.array((0.0, 0.0)) @ _rotation(angle_rad).T

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert not any(
        probe.reason == "frontier"
        and probe.source_arc_index == 0
        and np.linalg.norm(_stage_xy(probe.position) - midpoint) <= 1e-12
        for probe in ranking.probes
    )


@pytest.mark.parametrize("angle_deg", (0.0, 13.0))
def test_same_side_frontier_seam_accepts_large_local_normal_disagreement(
    angle_deg: float,
) -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-180.0, 0.0), (-8.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
                evidence_id="seeded-left",
            ),
            _ArcSpec(
                np.array(((8.0, 0.0), (180.0, 0.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
                evidence_id="returning-right",
            ),
        )
    )
    left_normal = np.array(
        (math.cos(math.radians(10.0)), math.sin(math.radians(10.0))),
    )
    right_normal = np.array(
        (math.cos(math.radians(170.0)), math.sin(math.radians(170.0))),
    )
    graph = dataclasses.replace(
        graph,
        arcs=tuple(
            dataclasses.replace(
                arc,
                vacuum_to_metal_normals=np.tile(normal, (len(arc.points_m), 1)),
            )
            for arc, normal in zip(graph.arcs, (left_normal, right_normal), strict=True)
        ),
    )
    angle_rad = math.radians(angle_deg)
    graph = _rotate_graph(graph, angle_rad)
    model = _rotate_model(
        _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,)),
        angle_rad,
    )
    midpoint = np.array((0.0, 0.0)) @ _rotation(angle_rad).T

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        model,
        domain,
        StagePosition(x=100.0 * _UM, y=-100.0 * _UM),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert ranking.probes[0].reason == "frontier"
    assert ranking.probes[0].source_arc_index == 0
    np.testing.assert_allclose(_stage_xy(ranking.probes[0].position), midpoint, atol=1e-12)


def test_frontier_seam_requires_both_outward_tangents_to_point_forward() -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    left_outward = np.array((math.cos(math.radians(100.0)), math.sin(math.radians(100.0))))
    right_outward = np.array((-left_outward[0], -left_outward[1]))
    left_endpoint = np.array((-8.0, 0.0)) * _UM
    right_endpoint = np.array((8.0, 0.0)) * _UM
    graph = _graph(
        (
            _ArcSpec(
                np.vstack((left_endpoint - 100.0 * _UM * left_outward, left_endpoint)),
                start_kind="domain_truncated",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.vstack((right_endpoint, right_endpoint - 100.0 * _UM * right_outward)),
                start_kind="frontier",
                end_kind="domain_truncated",
            ),
        )
    )

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,)),
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(
            field_of_view_m=22.4 * _UM,
            minimum_graph_corner_turn_rad=math.radians(120.0),
        ),
    )

    assert not any(
        probe.reason == "frontier" and np.linalg.norm(_stage_xy(probe.position)) <= 1e-12
        for probe in ranking.probes
    )


@pytest.mark.parametrize("angle_deg", (0.0, 30.0, 91.0))
def test_frontier_seam_closes_a_rotated_convex_corner_gap(angle_deg: float) -> None:
    """A ninety-degree corner has forward rays even though neither follows its diagonal chord."""
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    first_endpoint = np.array((-4.0, 0.0)) * _UM
    second_endpoint = np.array((0.0, 4.0)) * _UM
    graph = _graph(
        (
            _ArcSpec(
                np.vstack((first_endpoint - np.array((100.0, 0.0)) * _UM, first_endpoint)),
                start_kind="domain_truncated",
                end_kind="frontier",
                evidence_id="horizontal-corner-fragment",
            ),
            _ArcSpec(
                np.vstack((second_endpoint, second_endpoint + np.array((0.0, 100.0)) * _UM)),
                start_kind="frontier",
                end_kind="domain_truncated",
                evidence_id="vertical-corner-fragment",
            ),
        )
    )
    model = _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,))
    angle_rad = math.radians(angle_deg)
    expected_midpoint = 0.5 * (first_endpoint + second_endpoint) @ _rotation(angle_rad).T

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=100.0 * _UM, y=-100.0 * _UM),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert ranking.probes
    seam = ranking.probes[0]
    assert seam.reason == "frontier"
    assert seam.source_arc_index == 0
    assert _stage_xy(seam.position) == pytest.approx(expected_midpoint, abs=1e-12)


def test_frontier_seam_does_not_shortcut_an_already_connected_boundary() -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-180.0, 0.0), (-8.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
                evidence_id="connected-left",
            ),
            _ArcSpec(
                np.array(((8.0, 0.0), (180.0, 24.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
                evidence_id="connected-right",
            ),
            _ArcSpec(
                np.array(((180.0, 24.0), (-180.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="domain_truncated",
                evidence_id="existing-long-route",
            ),
        )
    )

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,)),
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert not any(
        probe.reason == "frontier" and np.linalg.norm(_stage_xy(probe.position)) <= 1e-12
        for probe in ranking.probes
    )
    assert not ranking.complete


def test_frontier_seam_does_not_connect_unrelated_unseeded_components() -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-180.0, 0.0), (-8.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.array(((8.0, 0.0), (180.0, 24.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
            ),
        )
    )

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        _model(),
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert not any(
        probe.reason == "frontier" and np.linalg.norm(_stage_xy(probe.position)) <= 1e-12
        for probe in ranking.probes
    )
    assert not ranking.complete


def test_seeded_route_does_not_activate_a_separate_unseeded_distractor_seam() -> None:
    domain = _domain(radius_m=220.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-80.0, -100.0), (80.0, -100.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="domain_truncated",
                evidence_id="seeded-route",
            ),
            _ArcSpec(
                np.array(((-180.0, 0.0), (-8.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
                evidence_id="unseeded-distractor-left",
            ),
            _ArcSpec(
                np.array(((8.0, 0.0), (180.0, 24.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
                evidence_id="unseeded-distractor-right",
            ),
        )
    )

    ranking = rank_boundary_probes(
        _evidence(domain, posterior=0.5, direct_coverage=0.0),
        graph,
        _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,)),
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert not any(
        probe.reason == "frontier"
        and probe.source_arc_index == 1
        and np.linalg.norm(_stage_xy(probe.position)) <= 1e-12
        for probe in ranking.probes
    )


@pytest.mark.parametrize("angle_deg", (13.0, 180.0))
def test_equal_frontier_seams_keep_graph_identity_order_under_rotation(angle_deg: float) -> None:
    domain = _domain(radius_m=260.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-220.0, 0.0), (-58.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.array(((-42.0, 0.0), (-10.0, 0.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
            ),
            _ArcSpec(
                np.array(((10.0, 0.0), (42.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.array(((58.0, 0.0), (220.0, 0.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
            ),
        )
    )
    model = _model(
        main_edge=_main_edge(arc_indices=(0, 1, 2, 3)),
        ambiguous_arc_indices=(0, 1, 2, 3),
    )
    _baseline_grid_x, baseline_grid_y, _, _, _ = _grid(domain)
    baseline_evidence = _evidence(
        domain,
        posterior=np.where(baseline_grid_y >= 0.0, 0.9, 0.1),
        direct_coverage=0.0,
    )
    config = _config(field_of_view_m=22.4 * _UM)
    baseline = rank_boundary_probes(
        baseline_evidence,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )
    expected_midpoints = np.array(((-50.0, 0.0), (50.0, 0.0))) * _UM
    baseline_seams = tuple(
        probe
        for probe in baseline.probes
        if any(
            np.linalg.norm(_stage_xy(probe.position) - midpoint) <= 1e-12
            for midpoint in expected_midpoints
        )
    )
    assert len(baseline_seams) == len(expected_midpoints)
    assert tuple(probe.source_arc_index for probe in baseline_seams) == (0, 2)
    np.testing.assert_allclose(
        np.array([_stage_xy(probe.position) for probe in baseline_seams]),
        expected_midpoints,
        atol=1e-12,
    )

    angle_rad = math.radians(angle_deg)
    rotation = _rotation(angle_rad)
    rotated_normal = np.array((0.0, 1.0)) @ rotation.T
    rotated_grid_x, rotated_grid_y, _, _, _ = _grid(domain)
    signed_normal = rotated_grid_x * rotated_normal[0] + rotated_grid_y * rotated_normal[1]
    rotated = rank_boundary_probes(
        _evidence(
            domain,
            posterior=np.where(signed_normal >= 0.0, 0.9, 0.1),
            direct_coverage=0.0,
        ),
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )

    rotated_midpoints = expected_midpoints @ rotation.T
    rotated_seams = tuple(
        probe
        for probe in rotated.probes
        if any(
            np.linalg.norm(_stage_xy(probe.position) - midpoint) <= 1e-12
            for midpoint in rotated_midpoints
        )
    )
    assert len(rotated_seams) == len(rotated_midpoints)
    assert tuple(probe.source_arc_index for probe in rotated_seams) == (0, 2)
    np.testing.assert_allclose(
        np.array([_stage_xy(probe.position) for probe in rotated_seams]),
        np.array([_stage_xy(probe.position) for probe in baseline_seams]) @ rotation.T,
        atol=1e-12,
    )


def test_equal_semantic_seams_rank_information_and_travel_before_graph_identity() -> None:
    domain = _domain(radius_m=260.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-220.0, 0.0), (-58.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.array(((-42.0, 0.0), (-10.0, 0.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
            ),
            _ArcSpec(
                np.array(((10.0, 0.0), (42.0, 0.0))) * _UM,
                start_kind="domain_truncated",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.array(((58.0, 0.0), (220.0, 0.0))) * _UM,
                start_kind="frontier",
                end_kind="domain_truncated",
            ),
        )
    )
    model = _model(
        main_edge=_main_edge(arc_indices=(0, 1, 2, 3)),
        ambiguous_arc_indices=(0, 1, 2, 3),
    )
    grid_x_m, _grid_y_m, _, _, _ = _grid(domain)

    ranking = rank_boundary_probes(
        _evidence(
            domain,
            posterior=np.where(grid_x_m < 0.0, 0.05, 0.5),
            direct_coverage=0.0,
        ),
        graph,
        model,
        domain,
        StagePosition(x=50.0 * _UM, y=0.0),
        _config(field_of_view_m=22.4 * _UM),
    )

    assert ranking.probes[0].source_arc_index == 2
    np.testing.assert_allclose(_stage_xy(ranking.probes[0].position), (50.0 * _UM, 0.0))


def test_equal_seams_from_the_same_arc_pair_keep_endpoint_identity_under_rotation() -> None:
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=5.0 * _UM)
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-50.0, 0.0), (50.0, 0.0))) * _UM,
                start_kind="frontier",
                end_kind="frontier",
            ),
            _ArcSpec(
                np.array(
                    (
                        (66.0, 0.0),
                        (80.0, 0.0),
                        (80.0, 40.0),
                        (-80.0, 40.0),
                        (-80.0, 0.0),
                        (-66.0, 0.0),
                    )
                )
                * _UM,
                start_kind="frontier",
                end_kind="frontier",
            ),
        )
    )
    model = _model(
        main_edge=_main_edge(arc_indices=(0, 1)),
        ambiguous_arc_indices=(0, 1),
    )
    _grid_x_m, grid_y_m, _, _, _ = _grid(domain)
    config = _config(field_of_view_m=22.4 * _UM)
    baseline = rank_boundary_probes(
        _evidence(
            domain,
            posterior=np.where(grid_y_m >= 0.0, 0.9, 0.1),
            direct_coverage=0.0,
        ),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )
    expected_midpoints = np.array(((-58.0, 0.0), (58.0, 0.0))) * _UM
    baseline_seams = tuple(
        probe
        for probe in baseline.probes
        if any(
            np.linalg.norm(_stage_xy(probe.position) - midpoint) <= 1e-12
            for midpoint in expected_midpoints
        )
    )
    assert len(baseline_seams) == len(expected_midpoints)
    assert tuple(probe.source_arc_index for probe in baseline_seams) == (0, 0)
    np.testing.assert_allclose(
        np.array([_stage_xy(probe.position) for probe in baseline_seams]),
        expected_midpoints,
        atol=1e-12,
    )

    angle_rad = math.pi
    rotation = _rotation(angle_rad)
    rotated_normal = np.array((0.0, 1.0)) @ rotation.T
    grid_x_m, grid_y_m, _, _, _ = _grid(domain)
    signed_normal = grid_x_m * rotated_normal[0] + grid_y_m * rotated_normal[1]
    rotated = rank_boundary_probes(
        _evidence(
            domain,
            posterior=np.where(signed_normal >= 0.0, 0.9, 0.1),
            direct_coverage=0.0,
        ),
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )

    rotated_midpoints = expected_midpoints @ rotation.T
    rotated_seams = tuple(
        probe
        for probe in rotated.probes
        if any(
            np.linalg.norm(_stage_xy(probe.position) - midpoint) <= 1e-12
            for midpoint in rotated_midpoints
        )
    )
    assert len(rotated_seams) == len(rotated_midpoints)
    assert tuple(probe.source_arc_index for probe in rotated_seams) == (0, 0)
    np.testing.assert_allclose(
        np.array([_stage_xy(probe.position) for probe in rotated_seams]),
        np.array([_stage_xy(probe.position) for probe in baseline_seams]) @ rotation.T,
        atol=1e-12,
    )


def test_exact_thirteen_degree_rotation_covariance() -> None:
    angle_rad = math.radians(13.0)
    center_m = (35.0 * _UM, -25.0 * _UM)
    domain = _domain(center_m=center_m, radius_m=180.0 * _UM)
    evidence = _evidence(domain, posterior=0.5, direct_coverage=0.0)
    graph = _graph(
        (
            _frontier_spec(
                endpoint_m=(25.0 * _UM, -10.0 * _UM),
                domain=domain,
            ),
        )
    )
    model = _model(
        main_edge=_main_edge(point_m=(5.0 * _UM, -10.0 * _UM), arc_indices=(0,)),
        ambiguous_arc_indices=(0,),
    )
    current = StagePosition(x=-40.0 * _UM, y=30.0 * _UM)
    config = _config(discovery_resolution_m=1.0)
    baseline = rank_boundary_probes(evidence, graph, model, domain, current, config)

    rotated_center = _rotated_xy(*center_m, angle_rad)
    rotated_domain = _domain(center_m=rotated_center, radius_m=domain.radius_m)
    rotated_evidence = _evidence(rotated_domain, posterior=0.5, direct_coverage=0.0)
    rotated_current_xy = _rotated_xy(
        float(current.x),
        float(current.y),
        angle_rad,
    )
    rotated = rank_boundary_probes(
        rotated_evidence,
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        rotated_domain,
        StagePosition(x=rotated_current_xy[0], y=rotated_current_xy[1]),
        config,
    )

    assert baseline.probes
    assert len(rotated.probes) == len(baseline.probes)
    unmatched = list(rotated.probes)
    rotation = _rotation(angle_rad)
    for probe in baseline.probes:
        expected_position = _stage_xy(probe.position) @ rotation.T
        expected_target = np.array((probe.target_x_m, probe.target_y_m)) @ rotation.T
        compatible = [
            (index, candidate)
            for index, candidate in enumerate(unmatched)
            if candidate.reason == probe.reason
            and candidate.source_arc_index == probe.source_arc_index
            and candidate.expected_information == pytest.approx(probe.expected_information)
        ]
        assert compatible
        match_index, match = min(
            compatible,
            key=lambda item: np.linalg.norm(_stage_xy(item[1].position) - expected_position),
        )
        assert _stage_xy(match.position) == pytest.approx(expected_position, abs=1e-12)
        assert (match.target_x_m, match.target_y_m) == pytest.approx(
            expected_target,
            abs=1e-12,
        )
        unmatched.pop(match_index)
    assert not unmatched
    assert rotated.complete is baseline.complete
    assert rotated.incomplete_reason == baseline.incomplete_reason
    assert rotated.unresolved_inradius_upper_bound_m == pytest.approx(
        baseline.unresolved_inradius_upper_bound_m,
        abs=1e-15,
    )


def test_current_stage_never_changes_probe_geometry_for_any_reason() -> None:
    corner_angle = math.radians(22.0)
    corner_tangent = np.array((math.cos(corner_angle), math.sin(corner_angle)))
    corner_normal = np.array((-corner_tangent[1], corner_tangent[0]))
    corner_center = np.array((0.0, 20.0)) * _UM
    domain = _domain(radius_m=240.0 * _UM, cell_size_m=10.0 * _UM)
    graph = _graph(
        (
            _frontier_spec(
                endpoint_m=(-70.0 * _UM, -70.0 * _UM),
                domain=domain,
            ),
            _ArcSpec(
                np.vstack((corner_center - 25.0 * _UM * corner_tangent, corner_center)),
                end_kind="ambiguous",
                evidence_id="mixed-corner-in",
            ),
            _ArcSpec(
                np.vstack(
                    (
                        corner_center,
                        corner_center + 25.0 * _UM * corner_normal,
                        corner_center - 25.0 * _UM * corner_tangent,
                    )
                ),
                start_kind="ambiguous",
                evidence_id="mixed-corner-out",
            ),
            _ArcSpec(
                _closed_box_m((75.0 * _UM, -55.0 * _UM)),
                status="hypothesized",
                direct_fraction=0.0,
                support=0.19,
                evidence_id="mixed-hypothesis",
            ),
        )
    )
    corner = BoundaryCorner(
        position=StagePosition(x=float(corner_center[0]), y=float(corner_center[1])),
        arc_index=1,
        point_index=1,
        signed_turn_rad=math.pi / 2.0,
        persistent_scales_m=(10.0 * _UM, 20.0 * _UM),
    )
    model = _model(
        main_edge=_main_edge(
            point_m=(-85.0 * _UM, -70.0 * _UM),
            arc_indices=(0,),
        ),
        corners=(corner,),
        ambiguous_arc_indices=(0, 1, 2, 3),
    )
    evidence = _evidence(
        domain,
        posterior=0.5,
        sampling_confidence=0.35,
        direct_coverage=0.0,
    )
    config = _config()

    from_lower_left = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=-180.0 * _UM, y=-180.0 * _UM),
        config,
    )
    from_upper_right = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=180.0 * _UM, y=180.0 * _UM),
        config,
    )

    assert {probe.reason for probe in from_lower_left.probes} == {
        "frontier",
        "corner",
        "hypothesis",
        "unknown_region",
    }
    assert {probe.reason for probe in from_upper_right.probes} == {
        "frontier",
        "corner",
        "hypothesis",
        "unknown_region",
    }
    assert sorted(_probe_fingerprint(probe) for probe in from_lower_left.probes) == sorted(
        _probe_fingerprint(probe) for probe in from_upper_right.probes
    )


def test_largest_unknown_square_is_ranked_before_smaller_unknown_square() -> None:
    domain = _domain(radius_m=160.0 * _UM, cell_size_m=10.0 * _UM)
    grid_x_m, grid_y_m, mask, _, _ = _grid(domain)
    coverage = mask.astype(np.float64)
    coverage[8:16, 8:16] = 0.0
    coverage[20:24, 20:24] = 0.0
    evidence = _evidence(domain, direct_coverage=coverage)
    graph, model = _resolved_graph_and_model()

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=60.0 * _UM, y=60.0 * _UM),
        _config(discovery_resolution_m=15.0 * _UM),
    )

    unknown = tuple(probe for probe in ranking.probes if probe.reason == "unknown_region")
    assert unknown
    expected_big_center = np.array(
        (
            float(np.mean(grid_x_m[8:16, 8:16])),
            float(np.mean(grid_y_m[8:16, 8:16])),
        )
    )
    assert (unknown[0].target_x_m, unknown[0].target_y_m) == pytest.approx(
        expected_big_center,
        abs=domain.cell_size_m,
    )
    assert not ranking.complete
    assert ranking.unresolved_inradius_upper_bound_m == pytest.approx(
        8.0 * domain.cell_size_m / math.sqrt(2.0),
        abs=1e-15,
    )


def test_adaptive_completion_retains_a_conservative_subresolution_bound() -> None:
    domain = _domain(radius_m=160.0 * _UM, cell_size_m=10.0 * _UM)
    _, _, mask, _, _ = _grid(domain)
    graph, model = _resolved_graph_and_model()
    config = _config(discovery_resolution_m=15.0 * _UM)

    fully_covered = _evidence(domain, direct_coverage=mask.astype(np.float64))
    complete = rank_boundary_probes(
        fully_covered,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )
    assert complete.complete
    assert complete.incomplete_reason is None
    assert complete.probes == ()
    assert complete.unresolved_inradius_upper_bound_m < config.discovery_resolution_m

    one_cell_gap = mask.astype(np.float64)
    centre = one_cell_gap.shape[0] // 2
    one_cell_gap[centre, centre] = 0.0
    subresolution = rank_boundary_probes(
        _evidence(domain, direct_coverage=one_cell_gap),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )
    assert subresolution.complete
    assert all(probe.reason != "unknown_region" for probe in subresolution.probes)
    assert subresolution.unresolved_inradius_upper_bound_m == pytest.approx(
        domain.cell_size_m / math.sqrt(2.0),
        abs=1e-15,
    )
    assert subresolution.unresolved_inradius_upper_bound_m < config.discovery_resolution_m

    equality_resolution = domain.cell_size_m / math.sqrt(2.0)
    equality = rank_boundary_probes(
        _evidence(domain, direct_coverage=one_cell_gap),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(discovery_resolution_m=equality_resolution),
    )
    assert equality.unresolved_inradius_upper_bound_m == pytest.approx(
        equality_resolution,
        abs=1e-15,
    )
    assert not equality.complete
    assert equality.incomplete_reason is not None


def test_thin_diagonal_unknown_cells_use_leaf_half_diagonal_bound() -> None:
    domain = _domain(radius_m=160.0 * _UM, cell_size_m=10.0 * _UM)
    _, _, mask, _, _ = _grid(domain)
    coverage = mask.astype(np.float64)
    diagonal_indices = np.arange(11, 19)
    coverage[diagonal_indices, diagonal_indices] = 0.0
    graph, model = _resolved_graph_and_model()
    config = _config(discovery_resolution_m=15.0 * _UM)

    ranking = rank_boundary_probes(
        _evidence(domain, direct_coverage=coverage),
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        config,
    )

    expected_leaf_bound = domain.cell_size_m / math.sqrt(2.0)
    assert ranking.unresolved_inradius_upper_bound_m == pytest.approx(
        expected_leaf_bound,
        abs=1e-15,
    )
    assert ranking.unresolved_inradius_upper_bound_m < config.discovery_resolution_m
    assert ranking.probes == ()
    assert ranking.complete
    assert ranking.incomplete_reason is None


def test_complete_domain_truncated_graph_does_not_wait_for_incomplete_model() -> None:
    domain = _domain(radius_m=160.0 * _UM, cell_size_m=10.0 * _UM)
    _, _, mask, _, _ = _grid(domain)
    evidence = _evidence(domain, direct_coverage=mask.astype(np.float64))
    graph = _graph(
        (
            _ArcSpec(
                np.array(((-160.0, 0.0), (160.0, 0.0))) * _UM,
                status="domain_truncated",
                start_kind="domain_truncated",
                end_kind="domain_truncated",
                evidence_id="domain-clipped-route",
            ),
        ),
        complete=True,
    )
    model = _model(
        main_edge=_main_edge(point_m=(0.0, 0.0), arc_indices=(0,)),
        ambiguous_arc_indices=(0,),
        complete=False,
    )

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=80.0 * _UM, y=-40.0 * _UM),
        _config(discovery_resolution_m=15.0 * _UM),
    )

    assert ranking.probes == ()
    assert ranking.complete
    assert ranking.incomplete_reason is None
    assert ranking.unresolved_inradius_upper_bound_m == 0.0


def test_complete_graph_waits_for_an_explicit_topology_evidence_gap() -> None:
    """A complete graph must not suppress a topology-owned local acquisition request."""
    domain = _domain(radius_m=160.0 * _UM, cell_size_m=10.0 * _UM)
    _, _, mask, _, _ = _grid(domain)
    evidence = _evidence(domain, direct_coverage=mask.astype(np.float64))
    graph, resolved = _resolved_graph_and_model()
    gap = BoundaryEvidenceGap(
        position=StagePosition(x=20.0 * _UM, y=10.0 * _UM),
        arc_index=0,
        point_index=2,
        kind="direct_straddle",
        direct_fraction=0.8,
    )
    model = dataclasses.replace(
        resolved,
        complete=False,
        ambiguous_arc_indices=(0,),
        evidence_gaps=(gap,),
    )

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(discovery_resolution_m=15.0 * _UM),
    )

    assert not ranking.complete
    assert ranking.incomplete_reason == "topology_evidence_gaps"
    assert ranking.probes
    assert ranking.probes[0].reason == "evidence_gap"
    assert ranking.probes[0].position == gap.position


def test_outside_frontier_candidates_are_rejected_not_clipped_to_circle() -> None:
    domain = _domain(radius_m=100.0 * _UM, cell_size_m=10.0 * _UM)
    _, _, mask, _, _ = _grid(domain)
    coverage = mask.astype(np.float64)
    centre = coverage.shape[0] // 2
    coverage[centre - 2 : centre + 2, centre - 2 : centre + 2] = 0.0
    evidence = _evidence(domain, direct_coverage=coverage)
    graph = _graph(
        (
            _frontier_spec(
                endpoint_m=(90.0 * _UM, 0.0),
                domain=domain,
            ),
        )
    )
    model = _model(main_edge=_main_edge(arc_indices=(0,)), ambiguous_arc_indices=(0,))

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=50.0 * _UM),
    )

    assert ranking.probes
    assert all(probe.source_arc_index != 0 for probe in ranking.probes)
    for probe in ranking.probes:
        position_radius = math.hypot(
            float(probe.position.x) - domain.center_x_m,
            float(probe.position.y) - domain.center_y_m,
        )
        target_radius = math.hypot(
            probe.target_x_m - domain.center_x_m,
            probe.target_y_m - domain.center_y_m,
        )
        assert position_radius <= domain.radius_m + 1e-15
        assert target_radius <= domain.radius_m + 1e-15


def test_frontier_targets_within_half_a_cell_are_deduplicated() -> None:
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=10.0 * _UM)
    grid_x_m, grid_y_m, _, _, _ = _grid(domain)
    local_threshold_y_m = np.where(grid_x_m < 50.0 * _UM, 2.45 * _UM, 33.75 * _UM)
    posterior = np.where(grid_y_m >= local_threshold_y_m, 0.9, 0.1)
    evidence = _evidence(
        domain,
        posterior=posterior,
        sampling_confidence=0.8,
        direct_coverage=0.0,
    )
    endpoint_um = ((-10.0, 0.0), (-10.0, 4.9), (50.0, 30.0), (50.0, 37.5))
    graph = _graph(
        tuple(
            _frontier_spec(
                endpoint_m=(x_um * _UM, y_um * _UM),
                domain=domain,
                evidence_id=f"frontier-{index}",
            )
            for index, (x_um, y_um) in enumerate(endpoint_um)
        )
    )
    model = _model(
        main_edge=_main_edge(arc_indices=(0, 1, 2, 3)),
        ambiguous_arc_indices=(0, 1, 2, 3),
    )

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=0.0, y=0.0),
        _config(field_of_view_m=40.0 * _UM),
    )

    frontiers = tuple(probe for probe in ranking.probes if probe.reason == "frontier")
    assert len(frontiers) == 3
    targets = np.array([(probe.target_x_m, probe.target_y_m) for probe in frontiers])
    for first_index in range(len(targets)):
        for second_index in range(first_index + 1, len(targets)):
            assert (
                np.linalg.norm(targets[first_index] - targets[second_index])
                >= 0.5 * domain.cell_size_m
            )


def test_equal_close_frontier_deduplication_is_thirteen_degree_covariant() -> None:
    angle_rad = math.radians(13.0)
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=10.0 * _UM)
    evidence = _evidence(
        domain,
        posterior=0.5,
        sampling_confidence=0.25,
        direct_coverage=0.0,
    )
    endpoints_m = (
        (0.0, 0.0),
        (1.0 * _UM, 4.79 * _UM),
    )
    assert np.linalg.norm(np.subtract(endpoints_m[1], endpoints_m[0])) < (0.5 * domain.cell_size_m)
    graph = _graph(
        tuple(
            _frontier_spec(
                endpoint_m=endpoint,
                domain=domain,
                evidence_id=f"covariant-close-frontier-{index}",
            )
            for index, endpoint in enumerate(endpoints_m)
        )
    )
    model = _model(
        main_edge=_main_edge(arc_indices=(0, 1)),
        ambiguous_arc_indices=(0, 1),
    )
    current = StagePosition(x=-80.0 * _UM, y=60.0 * _UM)
    config = _config(field_of_view_m=40.0 * _UM)

    baseline = rank_boundary_probes(evidence, graph, model, domain, current, config)
    rotated_current = _rotated_xy(float(current.x), float(current.y), angle_rad)
    rotated = rank_boundary_probes(
        evidence,
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=rotated_current[0], y=rotated_current[1]),
        config,
    )

    baseline_frontiers = tuple(probe for probe in baseline.probes if probe.reason == "frontier")
    rotated_frontiers = tuple(probe for probe in rotated.probes if probe.reason == "frontier")
    assert len(baseline_frontiers) == len(rotated_frontiers) == 3
    assert {probe.source_arc_index for probe in baseline_frontiers} == {0}
    assert {probe.source_arc_index for probe in rotated_frontiers} == {0}

    rotation = _rotation(angle_rad)
    unmatched = list(rotated_frontiers)
    for probe in baseline_frontiers:
        expected_position = _stage_xy(probe.position) @ rotation.T
        expected_target = np.array((probe.target_x_m, probe.target_y_m)) @ rotation.T
        match_index, match = min(
            enumerate(unmatched),
            key=lambda item: np.linalg.norm(_stage_xy(item[1].position) - expected_position),
        )
        assert _stage_xy(match.position) == pytest.approx(expected_position, abs=1e-12)
        assert np.array((match.target_x_m, match.target_y_m)) == pytest.approx(
            expected_target,
            abs=1e-12,
        )
        assert match.expected_information == pytest.approx(probe.expected_information)
        unmatched.pop(match_index)
    assert not unmatched


def test_equal_same_source_frontier_deduplication_is_thirteen_degree_covariant() -> None:
    angle_rad = math.radians(13.0)
    domain = _domain(radius_m=180.0 * _UM, cell_size_m=10.0 * _UM)
    evidence = _evidence(
        domain,
        posterior=0.5,
        sampling_confidence=0.25,
        direct_coverage=0.0,
    )
    graph = _graph((_frontier_spec(endpoint_m=(0.0, 0.0), domain=domain),))
    model = _model(
        main_edge=_main_edge(arc_indices=(0,)),
        ambiguous_arc_indices=(0,),
    )
    current = StagePosition(x=-80.0 * _UM, y=60.0 * _UM)
    config = _config(
        field_of_view_m=40.0 * _UM,
        normal_bracket_fraction=0.05,
    )

    baseline = rank_boundary_probes(evidence, graph, model, domain, current, config)
    rotated_current = _rotated_xy(float(current.x), float(current.y), angle_rad)
    rotated = rank_boundary_probes(
        evidence,
        _rotate_graph(graph, angle_rad),
        _rotate_model(model, angle_rad),
        domain,
        StagePosition(x=rotated_current[0], y=rotated_current[1]),
        config,
    )

    baseline_frontiers = tuple(probe for probe in baseline.probes if probe.reason == "frontier")
    rotated_frontiers = tuple(probe for probe in rotated.probes if probe.reason == "frontier")
    assert len(baseline_frontiers) == len(rotated_frontiers) == 1

    baseline_probe = baseline_frontiers[0]
    rotated_probe = rotated_frontiers[0]
    rotation = _rotation(angle_rad)
    assert _stage_xy(rotated_probe.position) == pytest.approx(
        _stage_xy(baseline_probe.position) @ rotation.T,
        abs=1e-12,
    )
    assert np.array((rotated_probe.target_x_m, rotated_probe.target_y_m)) == pytest.approx(
        np.array((baseline_probe.target_x_m, baseline_probe.target_y_m)) @ rotation.T,
        abs=1e-12,
    )
    assert rotated_probe.source_arc_index == baseline_probe.source_arc_index == 0
    assert rotated_probe.expected_information == pytest.approx(baseline_probe.expected_information)


def test_cross_reason_deduplication_keeps_the_higher_priority_frontier() -> None:
    domain = _domain(radius_m=160.0 * _UM, cell_size_m=10.0 * _UM)
    grid_x_m, grid_y_m, mask, _, _ = _grid(domain)
    coverage = mask.astype(np.float64)
    coverage[8:16, 8:16] = 0.0
    expected_target = np.array(
        (
            float(np.mean(grid_x_m[8:16, 8:16])),
            float(np.mean(grid_y_m[8:16, 8:16])),
        )
    )
    field_of_view_m = 40.0 * _UM
    advance_fraction = 0.75
    advance_m = min(
        field_of_view_m * advance_fraction,
        field_of_view_m - 2.0 * domain.cell_size_m,
    )
    endpoint = expected_target - np.array((advance_m, 0.0))
    posterior = np.where(grid_y_m >= expected_target[1], 0.9, 0.1)
    evidence = _evidence(
        domain,
        posterior=posterior,
        direct_coverage=coverage,
    )
    graph = _graph((_frontier_spec(endpoint_m=tuple(endpoint), domain=domain),))
    model = _model(main_edge=_main_edge(), ambiguous_arc_indices=(0,))

    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        StagePosition(x=100.0 * _UM, y=100.0 * _UM),
        _config(
            field_of_view_m=field_of_view_m,
            tangent_advance_fraction=advance_fraction,
            discovery_resolution_m=15.0 * _UM,
        ),
    )

    frontiers = tuple(probe for probe in ranking.probes if probe.reason == "frontier")
    assert frontiers
    kept = min(
        frontiers,
        key=lambda probe: np.linalg.norm(_stage_xy(probe.position) - expected_target),
    )
    assert _stage_xy(kept.position) == pytest.approx(expected_target, abs=1e-12)
    assert all(
        np.linalg.norm(np.array((probe.target_x_m, probe.target_y_m)) - expected_target)
        >= 0.5 * domain.cell_size_m
        for probe in ranking.probes
        if probe.reason == "unknown_region"
    )


def test_information_precedes_travel_and_travel_breaks_only_equal_information_ties() -> None:
    domain = _domain(radius_m=160.0 * _UM, cell_size_m=10.0 * _UM)
    grid_x_m, _, _, _, _ = _grid(domain)
    graph = _graph(
        (
            _ArcSpec(
                _closed_box_m((-50.0 * _UM, 0.0)),
                status="hypothesized",
                direct_fraction=0.0,
                support=0.2,
                evidence_id="left",
            ),
            _ArcSpec(
                _closed_box_m((50.0 * _UM, 0.0)),
                status="hypothesized",
                direct_fraction=0.0,
                support=0.2,
                evidence_id="right",
            ),
        )
    )
    model = _model(ambiguous_arc_indices=(0, 1))
    coverage = np.zeros_like(grid_x_m)
    asymmetric_sampling = np.where(grid_x_m < 0.0, 0.1, 0.8)
    information_ranked = rank_boundary_probes(
        _evidence(
            domain,
            posterior=0.5,
            sampling_confidence=asymmetric_sampling,
            direct_coverage=coverage,
        ),
        graph,
        model,
        domain,
        StagePosition(x=80.0 * _UM, y=0.0),
        _config(),
    )
    information_hypotheses = tuple(
        probe for probe in information_ranked.probes if probe.reason == "hypothesis"
    )
    assert information_hypotheses
    assert {probe.source_arc_index for probe in information_hypotheses} == {0, 1}
    assert information_hypotheses[0].source_arc_index == 0
    assert information_hypotheses[0].expected_information > max(
        probe.expected_information
        for probe in information_hypotheses
        if probe.source_arc_index == 1
    )

    equal_evidence = _evidence(
        domain,
        posterior=0.5,
        sampling_confidence=0.4,
        direct_coverage=coverage,
    )
    from_left = rank_boundary_probes(
        equal_evidence,
        graph,
        model,
        domain,
        StagePosition(x=-80.0 * _UM, y=0.0),
        _config(),
    )
    from_right = rank_boundary_probes(
        equal_evidence,
        graph,
        model,
        domain,
        StagePosition(x=80.0 * _UM, y=0.0),
        _config(),
    )
    left_hypotheses = tuple(probe for probe in from_left.probes if probe.reason == "hypothesis")
    right_hypotheses = tuple(probe for probe in from_right.probes if probe.reason == "hypothesis")
    assert left_hypotheses and right_hypotheses
    assert {probe.source_arc_index for probe in left_hypotheses} == {0, 1}
    assert {probe.source_arc_index for probe in right_hypotheses} == {0, 1}
    assert left_hypotheses[0].source_arc_index == 0
    assert right_hypotheses[0].source_arc_index == 1
    left_fingerprint = sorted(
        (
            probe.source_arc_index,
            float(probe.position.x),
            float(probe.position.y),
            probe.target_x_m,
            probe.target_y_m,
            probe.expected_information,
        )
        for probe in left_hypotheses
    )
    right_fingerprint = sorted(
        (
            probe.source_arc_index,
            float(probe.position.x),
            float(probe.position.y),
            probe.target_x_m,
            probe.target_y_m,
            probe.expected_information,
        )
        for probe in right_hypotheses
    )
    assert len(left_fingerprint) == len(right_fingerprint)
    for left, right in zip(left_fingerprint, right_fingerprint, strict=True):
        assert left[0] == right[0]
        assert left[1:] == pytest.approx(right[1:])
