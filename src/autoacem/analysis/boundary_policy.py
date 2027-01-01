"""Pure next-probe ranking for an evidence-derived carrier boundary.

The policy consumes only public stage-space evidence and morphology.  It emits immutable probe
intents; it never moves an instrument and never treats the caller's current position as geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from autoacem.instrument.types import StagePosition

from .carrier_topology import CarrierBoundaryModel
from .spatial_boundary import BoundaryArc, BoundaryGraph
from .spatial_flood import SpatialInferenceDomain, SpatialMetalPosterior

ProbeReason = Literal[
    "evidence_gap",
    "frontier",
    "corner",
    "hypothesis",
    "unknown_region",
]

_REASONS = frozenset(("evidence_gap", "frontier", "corner", "hypothesis", "unknown_region"))
_REASON_PRIORITY = {
    "evidence_gap": 0,
    "frontier": 1,
    "corner": 2,
    "hypothesis": 3,
    "unknown_region": 4,
}


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _stage_xy(position: object, name: str) -> tuple[float, float]:
    if not isinstance(position, StagePosition):
        raise TypeError(f"{name} must be StagePosition")
    if position.x is None or position.y is None:
        raise ValueError(f"{name} requires x and y")
    x_m = _finite_real(position.x, f"{name}.x")
    y_m = _finite_real(position.y, f"{name}.y")
    return x_m, y_m


def _xy_only_position(position: object, name: str) -> tuple[float, float]:
    x_m, y_m = _stage_xy(position, name)
    assert isinstance(position, StagePosition)
    if any(value is not None for value in (position.z, position.alpha, position.beta)):
        raise ValueError(f"{name} may set only x and y")
    return x_m, y_m


@dataclass(frozen=True)
class BoundaryProbeConfig:
    """Physical probe spacing and finite-resolution discovery contract."""

    field_of_view_m: float
    discovery_resolution_m: float
    minimum_direct_fraction: float = 0.25
    tangent_advance_fraction: float = 0.75
    normal_bracket_fraction: float = 0.50
    minimum_graph_corner_turn_rad: float = math.radians(35.0)

    def __post_init__(self) -> None:
        field_of_view = _finite_real(self.field_of_view_m, "field_of_view_m")
        discovery_resolution = _finite_real(
            self.discovery_resolution_m,
            "discovery_resolution_m",
        )
        minimum_direct = _finite_real(
            self.minimum_direct_fraction,
            "minimum_direct_fraction",
        )
        tangent_fraction = _finite_real(
            self.tangent_advance_fraction,
            "tangent_advance_fraction",
        )
        normal_fraction = _finite_real(
            self.normal_bracket_fraction,
            "normal_bracket_fraction",
        )
        minimum_corner_turn = _finite_real(
            self.minimum_graph_corner_turn_rad,
            "minimum_graph_corner_turn_rad",
        )
        if field_of_view <= 0.0:
            raise ValueError("field_of_view_m must be positive")
        if discovery_resolution <= 0.0:
            raise ValueError("discovery_resolution_m must be positive")
        if not 0.0 <= minimum_direct <= 1.0:
            raise ValueError("minimum_direct_fraction must lie in [0, 1]")
        for name, fraction in (
            ("tangent_advance_fraction", tangent_fraction),
            ("normal_bracket_fraction", normal_fraction),
        ):
            if not 0.0 < fraction <= 1.0:
                raise ValueError(f"{name} must lie in (0, 1]")
        if not 0.0 < minimum_corner_turn < math.pi:
            raise ValueError("minimum_graph_corner_turn_rad must lie in (0, pi)")
        object.__setattr__(self, "field_of_view_m", field_of_view)
        object.__setattr__(self, "discovery_resolution_m", discovery_resolution)
        object.__setattr__(self, "minimum_direct_fraction", minimum_direct)
        object.__setattr__(self, "tangent_advance_fraction", tangent_fraction)
        object.__setattr__(self, "normal_bracket_fraction", normal_fraction)
        object.__setattr__(
            self,
            "minimum_graph_corner_turn_rad",
            minimum_corner_turn,
        )


@dataclass(frozen=True)
class ProbeIntent:
    """One bounded stage-space acquisition intent and its evidence target."""

    position: StagePosition
    reason: ProbeReason
    target_x_m: float
    target_y_m: float
    expected_information: float
    source_arc_index: int | None

    def __post_init__(self) -> None:
        _xy_only_position(self.position, "position")
        if self.reason not in _REASONS:
            raise ValueError(f"unsupported probe reason: {self.reason!r}")
        target_x = _finite_real(self.target_x_m, "target_x_m")
        target_y = _finite_real(self.target_y_m, "target_y_m")
        information = _finite_real(self.expected_information, "expected_information")
        if not 0.0 <= information <= 1.0:
            raise ValueError("expected_information must lie in [0, 1]")
        source = self.source_arc_index
        if source is not None:
            if isinstance(source, (bool, np.bool_)) or not isinstance(
                source,
                (int, np.integer),
            ):
                raise TypeError("source_arc_index must be a non-negative integer or None")
            source = int(source)
            if source < 0:
                raise ValueError("source_arc_index must be a non-negative integer or None")
        object.__setattr__(self, "target_x_m", target_x)
        object.__setattr__(self, "target_y_m", target_y)
        object.__setattr__(self, "expected_information", information)
        object.__setattr__(self, "source_arc_index", source)


@dataclass(frozen=True)
class BoundaryProbeRanking:
    """Immutable ranked probes and the remaining finite-resolution guarantee."""

    probes: tuple[ProbeIntent, ...]
    complete: bool
    incomplete_reason: str | None
    unresolved_inradius_upper_bound_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.probes, tuple) or not all(
            isinstance(probe, ProbeIntent) for probe in self.probes
        ):
            raise TypeError("probes must be a tuple of ProbeIntent values")
        if not isinstance(self.complete, bool):
            raise TypeError("complete must be bool")
        bound = _finite_real(
            self.unresolved_inradius_upper_bound_m,
            "unresolved_inradius_upper_bound_m",
        )
        if bound < 0.0:
            raise ValueError("unresolved_inradius_upper_bound_m must be non-negative")
        if self.complete:
            if self.incomplete_reason is not None:
                raise ValueError("a complete ranking cannot have an incomplete reason")
            if self.probes:
                raise ValueError("a complete ranking cannot contain probes")
        elif not isinstance(self.incomplete_reason, str) or not self.incomplete_reason:
            raise ValueError("an incomplete ranking requires a non-empty reason")
        object.__setattr__(self, "unresolved_inradius_upper_bound_m", bound)


@dataclass(frozen=True)
class _FrontierEndpoint:
    arc_index: int
    endpoint_index: int
    component_id: int
    position_m: np.ndarray
    outward_tangent: np.ndarray
    metal_normal: np.ndarray


@dataclass(frozen=True, order=True)
class _SeamPriority:
    semantic: tuple[int, int, int]
    stable_identity: tuple[tuple[int, int], tuple[int, int]]


def rank_boundary_probes(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    model: CarrierBoundaryModel,
    domain: SpatialInferenceDomain,
    current_stage: StagePosition,
    config: BoundaryProbeConfig,
) -> BoundaryProbeRanking:
    """Return deterministic evidence-only probes for the current partial boundary."""
    _validate_inputs(evidence, graph, model, domain, current_stage, config)
    current_x_m, current_y_m = _stage_xy(current_stage, "current_stage")
    incidence = _vertex_incidence(graph)
    internal_bridge_arc_indices = _internal_bridge_arc_indices(graph, incidence)

    candidates: list[ProbeIntent] = []
    seam_priorities: dict[tuple[object, ...], _SeamPriority] = {}
    if evidence.posterior_mean is not None:
        candidates.extend(_evidence_gap_candidates(evidence, graph, model))
        seam_candidates = _frontier_seam_candidates(
            evidence,
            graph,
            model,
            config,
            incidence,
        )
        for candidate, priority in seam_candidates:
            identity = _probe_identity(candidate)
            incumbent = seam_priorities.get(identity)
            if incumbent is None or priority < incumbent:
                seam_priorities[identity] = priority
            candidates.append(candidate)
        candidates.extend(
            _frontier_candidates(
                evidence,
                graph,
                domain,
                config,
                incidence,
                internal_bridge_arc_indices,
            )
        )
        candidates.extend(
            _corner_candidates(
                evidence,
                graph,
                model,
                domain,
                config,
                incidence,
            )
        )
        candidates.extend(
            _morphology_ambiguity_candidates(
                evidence,
                graph,
                model,
                config,
            )
        )
        candidates.extend(_hypothesis_candidates(evidence, graph, domain, config))

    unknown_candidates, unresolved_bound = _unknown_region_candidates(
        evidence,
        domain,
        config,
    )
    candidates.extend(unknown_candidates)
    legal = tuple(
        candidate
        for candidate in candidates
        if _inside_domain(
            candidate.position.x,
            candidate.position.y,
            domain,
        )
        and _inside_domain(candidate.target_x_m, candidate.target_y_m, domain)
    )
    deduplicated = _deduplicate_candidates(
        legal,
        evidence.cell_size_m,
        internal_bridge_arc_indices,
        seam_priorities,
    )
    ranked = tuple(
        sorted(
            deduplicated,
            key=lambda probe: _ranking_key(
                probe,
                current_x_m,
                current_y_m,
                internal_bridge_arc_indices,
                seam_priorities,
            ),
        )
    )

    incomplete_reason = _incomplete_reason(
        evidence,
        graph,
        model,
        unresolved_bound,
        config.discovery_resolution_m,
    )
    return BoundaryProbeRanking(
        probes=ranked,
        complete=incomplete_reason is None,
        incomplete_reason=incomplete_reason,
        unresolved_inradius_upper_bound_m=unresolved_bound,
    )


def _validate_inputs(
    evidence: object,
    graph: object,
    model: object,
    domain: object,
    current_stage: object,
    config: object,
) -> None:
    if not isinstance(evidence, SpatialMetalPosterior):
        raise TypeError("evidence must be SpatialMetalPosterior")
    if not isinstance(graph, BoundaryGraph):
        raise TypeError("graph must be BoundaryGraph")
    if not isinstance(model, CarrierBoundaryModel):
        raise TypeError("model must be CarrierBoundaryModel")
    if not isinstance(domain, SpatialInferenceDomain):
        raise TypeError("domain must be SpatialInferenceDomain")
    if not isinstance(config, BoundaryProbeConfig):
        raise TypeError("config must be BoundaryProbeConfig")
    _stage_xy(current_stage, "current_stage")
    center_x = _finite_real(domain.center_x_m, "domain.center_x_m")
    center_y = _finite_real(domain.center_y_m, "domain.center_y_m")
    radius = _finite_real(domain.radius_m, "domain.radius_m")
    cell_size = _finite_real(domain.cell_size_m, "domain.cell_size_m")
    if radius <= 0.0 or cell_size <= 0.0:
        raise ValueError("domain radius and cell size must be positive")
    if graph.input_digest != evidence.input_digest:
        raise ValueError("graph and evidence input digests differ")
    if not math.isclose(evidence.cell_size_m, cell_size, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("domain and evidence cell sizes differ")
    if not math.isclose(
        evidence.origin_x_m,
        center_x - radius,
        rel_tol=1e-12,
        abs_tol=1e-15,
    ) or not math.isclose(
        evidence.origin_y_m,
        center_y - radius,
        rel_tol=1e-12,
        abs_tol=1e-15,
    ):
        raise ValueError("domain and evidence origins differ")
    expected_size = math.ceil(2.0 * radius / cell_size)
    if evidence.domain_mask.shape != (expected_size, expected_size):
        raise ValueError("domain and evidence grid shapes differ")


def _vertex_incidence(
    graph: BoundaryGraph,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    incidence: list[list[tuple[int, int]]] = [[] for _ in graph.vertices]
    for arc_index, arc in enumerate(graph.arcs):
        incidence[arc.vertex_ids[0]].append((arc_index, 0))
        incidence[arc.vertex_ids[1]].append((arc_index, -1))
    return tuple(tuple(endpoint_refs) for endpoint_refs in incidence)


def _internal_bridge_arc_indices(
    graph: BoundaryGraph,
    incidence: tuple[tuple[tuple[int, int], ...], ...],
) -> frozenset[int]:
    return frozenset(
        arc_index
        for arc_index, arc in enumerate(graph.arcs)
        if arc.status in ("frontier", "hypothesized")
        and all(
            any(
                incident_arc_index != arc_index
                and graph.arcs[incident_arc_index].status == "confirmed"
                for incident_arc_index, _ in incidence[vertex_id]
            )
            for vertex_id in arc.vertex_ids
        )
    )


def _arc_component_ids(
    graph: BoundaryGraph,
    incidence: tuple[tuple[tuple[int, int], ...], ...],
) -> tuple[int, ...]:
    component_by_vertex = [-1] * len(graph.vertices)
    component_id = 0
    for seed_vertex in range(len(graph.vertices)):
        if component_by_vertex[seed_vertex] >= 0:
            continue
        component_by_vertex[seed_vertex] = component_id
        pending = [seed_vertex]
        while pending:
            vertex_id = pending.pop()
            for arc_index, _endpoint_index in incidence[vertex_id]:
                for neighbor in graph.arcs[arc_index].vertex_ids:
                    if component_by_vertex[neighbor] >= 0:
                        continue
                    component_by_vertex[neighbor] = component_id
                    pending.append(neighbor)
        component_id += 1
    return tuple(component_by_vertex[arc.vertex_ids[0]] for arc in graph.arcs)


def _frontier_seam_candidates(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    model: CarrierBoundaryModel,
    config: BoundaryProbeConfig,
    incidence: tuple[tuple[tuple[int, int], ...], ...],
) -> tuple[tuple[ProbeIntent, _SeamPriority], ...]:
    """Return local midpoint probes that can join two facing route fragments."""
    component_by_arc = _arc_component_ids(graph, incidence)
    seeded_arc_indices = {
        arc_index for arc_index in model.ambiguous_arc_indices if arc_index < len(graph.arcs)
    }
    if model.main_edge is not None:
        seeded_arc_indices.update(
            arc_index for arc_index in model.main_edge.arc_indices if arc_index < len(graph.arcs)
        )
    corner_arc_indices = {
        corner.arc_index for corner in model.corners if corner.arc_index < len(graph.arcs)
    }
    seeded_components = {component_by_arc[index] for index in seeded_arc_indices}
    corner_components = {component_by_arc[index] for index in corner_arc_indices}
    relevant_components = seeded_components | corner_components
    if not relevant_components:
        return ()

    endpoints: list[_FrontierEndpoint] = []
    for vertex_id, endpoint_refs in enumerate(incidence):
        vertex = graph.vertices[vertex_id]
        if vertex.kind != "frontier" or len(endpoint_refs) != 1:
            continue
        arc_index, endpoint_index = endpoint_refs[0]
        arc = graph.arcs[arc_index]
        outward_tangent = -_arc_interior_tangent(arc, endpoint_index)
        metal_normal = np.array(
            arc.vacuum_to_metal_normals[endpoint_index],
            dtype=np.float64,
            copy=True,
        )
        metal_normal /= np.linalg.norm(metal_normal)
        endpoints.append(
            _FrontierEndpoint(
                arc_index=arc_index,
                endpoint_index=endpoint_index,
                component_id=component_by_arc[arc_index],
                position_m=np.array(
                    (float(vertex.position.x), float(vertex.position.y)),
                    dtype=np.float64,
                ),
                outward_tangent=outward_tangent,
                metal_normal=metal_normal,
            )
        )

    forward_tolerance = 64.0 * np.finfo(np.float64).eps
    distance_tolerance_m = max(
        1e-15,
        64.0 * np.finfo(np.float64).eps * config.field_of_view_m,
    )
    candidates: list[tuple[ProbeIntent, _SeamPriority]] = []
    for first_index in range(len(endpoints) - 1):
        first = endpoints[first_index]
        for second in endpoints[first_index + 1 :]:
            if first.component_id == second.component_id:
                continue
            component_pair = (first.component_id, second.component_id)
            if not any(component in relevant_components for component in component_pair):
                continue
            chord = second.position_m - first.position_m
            gap_m = float(np.linalg.norm(chord))
            if (
                gap_m <= distance_tolerance_m
                or gap_m > config.field_of_view_m + distance_tolerance_m
            ):
                continue
            chord_direction = chord / gap_m
            if (
                float(np.dot(first.outward_tangent, chord_direction)) <= forward_tolerance
                or float(np.dot(second.outward_tangent, -chord_direction)) <= forward_tolerance
            ):
                continue
            # The chord across a convex corner is diagonal to both measured fragments.  Requiring
            # each tangent to align within the graph corner angle therefore rejects the very
            # ninety-degree corners that define a tooth.  Positive forward projection is the
            # rotation-invariant condition: both fragments lead into this local unresolved gap.
            # Local normal disagreement is geometric evidence, not a failure.  The public graph
            # permits each normal anywhere in its traversal-left half-plane, so pairwise normal
            # agreement is neither necessary nor sufficient.  What matters locally is whether
            # both observations put metal in the same half-plane of this proposed seam chord.
            chord_normal = np.array((-chord_direction[1], chord_direction[0]))
            side_product = float(
                np.dot(first.metal_normal, chord_normal) * np.dot(second.metal_normal, chord_normal)
            )
            if side_product <= 64.0 * np.finfo(np.float64).eps:
                continue

            midpoint = 0.5 * (first.position_m + second.position_m)
            if _direct_probe_footprint_covered(
                evidence,
                midpoint,
                config.field_of_view_m,
                config.minimum_direct_fraction,
            ):
                continue

            source_arc_index = min(first.arc_index, second.arc_index)
            seeded_count = len(set(component_pair) & seeded_components)
            corner_count = len(set(component_pair) & corner_components)
            endpoint_identity = tuple(
                sorted(
                    (
                        (first.arc_index, 0 if first.endpoint_index == 0 else 1),
                        (second.arc_index, 0 if second.endpoint_index == 0 else 1),
                    )
                )
            )
            priority = _SeamPriority(
                semantic=(
                    -seeded_count,
                    -corner_count,
                    round(gap_m / distance_tolerance_m),
                ),
                stable_identity=endpoint_identity,
            )
            candidates.append(
                (
                    _intent_at(
                        evidence,
                        midpoint,
                        "frontier",
                        source_arc_index,
                    ),
                    priority,
                )
            )
    return tuple(candidates)


def _frontier_candidates(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    domain: SpatialInferenceDomain,
    config: BoundaryProbeConfig,
    incidence: tuple[tuple[tuple[int, int], ...], ...],
    internal_bridge_arc_indices: frozenset[int],
) -> tuple[ProbeIntent, ...]:
    candidates: list[ProbeIntent] = []
    configured_advance_m = config.field_of_view_m * config.tangent_advance_fraction
    two_cell_overlap_limit_m = config.field_of_view_m - 2.0 * evidence.cell_size_m
    continuity_limit_m = (
        two_cell_overlap_limit_m if two_cell_overlap_limit_m > 0.0 else evidence.cell_size_m
    )
    advance_m = min(configured_advance_m, continuity_limit_m)
    bracket_m = config.field_of_view_m * config.normal_bracket_fraction

    for arc_index in sorted(internal_bridge_arc_indices):
        arc = graph.arcs[arc_index]
        point_index = min(
            range(len(arc.points_m)),
            key=lambda index: (
                float(arc.direct_fraction[index]),
                float(arc.support[index]),
                index,
            ),
        )
        point = np.asarray(arc.points_m[point_index], dtype=np.float64)
        if _direct_probe_footprint_covered(
            evidence,
            point,
            config.field_of_view_m,
            config.minimum_direct_fraction,
        ):
            continue
        candidates.append(
            _intent_at(
                evidence,
                point,
                "frontier",
                arc_index,
            )
        )

    for arc_index, arc in enumerate(graph.arcs):
        for endpoint_index, vertex_id in ((0, arc.vertex_ids[0]), (-1, arc.vertex_ids[1])):
            vertex = graph.vertices[vertex_id]
            if len(incidence[vertex_id]) != 1 or vertex.kind == "domain_truncated":
                continue
            if vertex.kind != "frontier" and arc.status != "frontier":
                continue
            point = np.asarray(arc.points_m[endpoint_index], dtype=np.float64)
            tangent = np.array(arc.tangents[endpoint_index], dtype=np.float64, copy=True)
            if endpoint_index == 0:
                tangent = -tangent
            tangent /= np.linalg.norm(tangent)
            normal = np.array(
                arc.vacuum_to_metal_normals[endpoint_index],
                dtype=np.float64,
                copy=True,
            )
            normal /= np.linalg.norm(normal)
            primary = point + advance_m * tangent
            primary_observed = _direct_center_observed(evidence, primary)
            if not primary_observed:
                candidates.append(
                    _intent_at(
                        evidence,
                        primary,
                        "frontier",
                        arc_index,
                    )
                )
            needs_bracket = primary_observed or not _predicted_straddle(
                evidence,
                primary,
                normal,
                graph.threshold,
                config.field_of_view_m,
            )
            if needs_bracket:
                for direction in (-1.0, 1.0):
                    bracket = primary + direction * bracket_m * normal
                    if _direct_center_observed(evidence, bracket):
                        continue
                    candidates.append(
                        _intent_at(
                            evidence,
                            bracket,
                            "frontier",
                            arc_index,
                        )
                    )
    return tuple(candidates)


def _corner_candidates(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    model: CarrierBoundaryModel,
    domain: SpatialInferenceDomain,
    config: BoundaryProbeConfig,
    incidence: tuple[tuple[tuple[int, int], ...], ...],
) -> tuple[ProbeIntent, ...]:
    candidates: list[ProbeIntent] = []
    offset_m = min(
        config.field_of_view_m,
        config.field_of_view_m * config.normal_bracket_fraction,
    )
    ambiguous_indices = frozenset(model.ambiguous_arc_indices)
    for corner in model.corners:
        if corner.arc_index >= len(graph.arcs):
            continue
        if corner.arc_index not in ambiguous_indices and not _ambiguous_at_corner(graph, corner):
            continue
        arc = graph.arcs[corner.arc_index]
        point_index = min(corner.point_index, len(arc.points_m) - 1)
        tangent = np.array(arc.tangents[point_index], dtype=np.float64, copy=True)
        tangent /= np.linalg.norm(tangent)
        normal = np.array(
            arc.vacuum_to_metal_normals[point_index],
            dtype=np.float64,
            copy=True,
        )
        normal /= np.linalg.norm(normal)
        center = np.array(
            (float(corner.position.x), float(corner.position.y)),
            dtype=np.float64,
        )
        for axis in (tangent, normal):
            for direction in (-1.0, 1.0):
                target = center + direction * offset_m * axis
                if _direct_center_observed(evidence, target):
                    continue
                candidates.append(
                    _intent_at(
                        evidence,
                        target,
                        "corner",
                        corner.arc_index,
                    )
                )
    candidates.extend(
        _incidence_corner_candidates(
            evidence,
            graph,
            model,
            config,
            incidence,
            offset_m,
        )
    )
    return tuple(candidates)


def _incidence_corner_candidates(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    model: CarrierBoundaryModel,
    config: BoundaryProbeConfig,
    incidence: tuple[tuple[tuple[int, int], ...], ...],
    offset_m: float,
) -> tuple[ProbeIntent, ...]:
    candidates: list[ProbeIntent] = []
    ambiguous_indices = frozenset(model.ambiguous_arc_indices)
    for vertex_id, endpoint_refs in enumerate(incidence):
        if len(endpoint_refs) < 2:
            continue
        vertex = graph.vertices[vertex_id]
        incident_indices = frozenset(arc_index for arc_index, _ in endpoint_refs)
        actionable = vertex.kind in ("ambiguous", "corner", "frontier") or any(
            graph.arcs[arc_index].status in ("frontier", "hypothesized")
            for arc_index in incident_indices
        )
        if not actionable:
            continue

        best_pair: tuple[float, int, int, np.ndarray, np.ndarray] | None = None
        for first_index in range(len(endpoint_refs) - 1):
            first_arc_index, first_endpoint_index = endpoint_refs[first_index]
            first_tangent = _arc_interior_tangent(
                graph.arcs[first_arc_index],
                first_endpoint_index,
            )
            for second_index in range(first_index + 1, len(endpoint_refs)):
                second_arc_index, second_endpoint_index = endpoint_refs[second_index]
                second_tangent = _arc_interior_tangent(
                    graph.arcs[second_arc_index],
                    second_endpoint_index,
                )
                cosine = float(np.clip(abs(np.dot(first_tangent, second_tangent)), 0.0, 1.0))
                turn_rad = math.acos(cosine)
                if turn_rad + 1e-12 < config.minimum_graph_corner_turn_rad:
                    continue
                pair_key = (
                    -turn_rad,
                    min(first_arc_index, second_arc_index),
                    max(first_arc_index, second_arc_index),
                )
                if best_pair is None or pair_key < best_pair[:3]:
                    best_pair = (
                        pair_key[0],
                        pair_key[1],
                        pair_key[2],
                        first_tangent,
                        second_tangent,
                    )
        if best_pair is None:
            continue

        _, first_arc_index, second_arc_index, first_axis, second_axis = best_pair
        source_arc_index = min(
            (first_arc_index, second_arc_index),
            key=lambda arc_index: _corner_source_key(
                graph.arcs[arc_index],
                arc_index,
                ambiguous_indices,
            ),
        )
        center = np.array(
            (float(vertex.position.x), float(vertex.position.y)),
            dtype=np.float64,
        )
        for axis in (first_axis, second_axis):
            for direction in (-1.0, 1.0):
                target = center + direction * offset_m * axis
                if _direct_center_observed(evidence, target):
                    continue
                candidates.append(
                    _intent_at(
                        evidence,
                        target,
                        "corner",
                        source_arc_index,
                    )
                )
    return tuple(candidates)


def _arc_interior_tangent(arc: BoundaryArc, endpoint_index: int) -> np.ndarray:
    tangent = np.array(arc.tangents[endpoint_index], dtype=np.float64, copy=True)
    if endpoint_index == -1:
        tangent = -tangent
    tangent /= np.linalg.norm(tangent)
    return tangent


def _corner_source_key(
    arc: BoundaryArc,
    arc_index: int,
    ambiguous_indices: frozenset[int],
) -> tuple[int, int]:
    if arc.status == "frontier":
        priority = 0
    elif arc.status == "hypothesized":
        priority = 1
    elif arc_index in ambiguous_indices:
        priority = 2
    else:
        priority = 3
    return priority, arc_index


def _ambiguous_at_corner(graph: BoundaryGraph, corner: object) -> bool:
    position = corner.position
    x_m = float(position.x)
    y_m = float(position.y)
    tolerance_m = max((vertex.position_sigma_m for vertex in graph.vertices), default=0.0)
    tolerance_m = max(tolerance_m, 1e-15)
    return any(
        vertex.kind in ("ambiguous", "corner")
        and math.hypot(float(vertex.position.x) - x_m, float(vertex.position.y) - y_m)
        <= tolerance_m
        for vertex in graph.vertices
    )


def _hypothesis_candidates(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    domain: SpatialInferenceDomain,
    config: BoundaryProbeConfig,
) -> tuple[ProbeIntent, ...]:
    candidates: list[ProbeIntent] = []
    for arc_index, arc in enumerate(graph.arcs):
        if arc.status != "hypothesized":
            continue
        choices: list[tuple[float, float, float]] = []
        for point in _arc_sample_points(arc):
            x_m = float(point[0])
            y_m = float(point[1])
            if not _inside_domain(x_m, y_m, domain):
                continue
            if _directly_covered(
                evidence,
                x_m,
                y_m,
                config.discovery_resolution_m,
            ):
                continue
            information = _information_at(evidence, x_m, y_m)
            choices.append((information, x_m, y_m))
        if not choices:
            continue
        information, x_m, y_m = min(
            choices,
            key=lambda choice: (-choice[0], choice[1], choice[2]),
        )
        candidates.append(
            ProbeIntent(
                position=StagePosition(x=x_m, y=y_m),
                reason="hypothesis",
                target_x_m=x_m,
                target_y_m=y_m,
                expected_information=information,
                source_arc_index=arc_index,
            )
        )
    return tuple(candidates)


def _evidence_gap_candidates(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    model: CarrierBoundaryModel,
) -> tuple[ProbeIntent, ...]:
    """Turn exact topology-owned missing observations into acquisition intents."""
    return tuple(
        _intent_at(
            evidence,
            np.array((float(gap.position.x), float(gap.position.y)), dtype=np.float64),
            "evidence_gap",
            gap.arc_index,
        )
        for gap in model.evidence_gaps
        if gap.arc_index < len(graph.arcs)
    )


def _morphology_ambiguity_candidates(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    model: CarrierBoundaryModel,
    config: BoundaryProbeConfig,
) -> tuple[ProbeIntent, ...]:
    """Confirm unresolved morphology before extending an already known main edge."""
    if model.main_edge is None:
        return ()
    main_point = np.array(
        (model.main_edge.point_x_m, model.main_edge.point_y_m),
        dtype=np.float64,
    )
    main_normal = np.array(
        (-model.main_edge.tangent_y, model.main_edge.tangent_x),
        dtype=np.float64,
    )
    candidates: list[ProbeIntent] = []
    for arc_index in sorted(set(model.ambiguous_arc_indices)):
        if arc_index >= len(graph.arcs):
            continue
        arc = graph.arcs[arc_index]
        if arc.status != "confirmed":
            continue
        arc_length_m = float(np.sum(np.linalg.norm(np.diff(arc.points_m, axis=0), axis=1)))
        offsets_m = np.abs((np.asarray(arc.points_m) - main_point) @ main_normal)
        if (
            arc_length_m < 2.0 * config.field_of_view_m
            or float(np.max(offsets_m)) <= evidence.cell_size_m
        ):
            continue
        samples: list[tuple[float, float, int, np.ndarray]] = []
        for point_index, point in enumerate(arc.points_m):
            samples.append(
                (
                    float(arc.direct_fraction[point_index]),
                    float(arc.support[point_index]),
                    2 * point_index,
                    np.asarray(point, dtype=np.float64),
                )
            )
        for point_index, (first, second) in enumerate(
            zip(arc.points_m[:-1], arc.points_m[1:], strict=True)
        ):
            samples.append(
                (
                    0.5
                    * (
                        float(arc.direct_fraction[point_index])
                        + float(arc.direct_fraction[point_index + 1])
                    ),
                    0.5 * (float(arc.support[point_index]) + float(arc.support[point_index + 1])),
                    2 * point_index + 1,
                    0.5
                    * (np.asarray(first, dtype=np.float64) + np.asarray(second, dtype=np.float64)),
                )
            )
        unresolved = tuple(
            sample
            for sample in samples
            if not _direct_probe_footprint_covered(
                evidence,
                sample[3],
                config.field_of_view_m,
                config.minimum_direct_fraction,
            )
        )
        if not unresolved:
            continue
        _direct_fraction, _support, _identity, point = min(
            unresolved,
            key=lambda sample: (
                sample[0],
                sample[1],
                -_information_at(evidence, float(sample[3][0]), float(sample[3][1])),
                sample[2],
            ),
        )
        # Different local normals along one metal/vacuum contour are retained as evidence.  A
        # centred frame supplies both sides of the locally measured boundary without asking
        # those normals to agree with the main edge or with one another.
        candidates.append(_intent_at(evidence, point, "corner", arc_index))
    return tuple(candidates)


def _arc_sample_points(arc: BoundaryArc) -> np.ndarray:
    midpoints = 0.5 * (arc.points_m[:-1] + arc.points_m[1:])
    return np.vstack((arc.points_m[:-1], midpoints))


def _intent_at(
    evidence: SpatialMetalPosterior,
    point_m: np.ndarray,
    reason: ProbeReason,
    source_arc_index: int | None,
    *,
    information: float | None = None,
) -> ProbeIntent:
    x_m = float(point_m[0])
    y_m = float(point_m[1])
    return ProbeIntent(
        position=StagePosition(x=x_m, y=y_m),
        reason=reason,
        target_x_m=x_m,
        target_y_m=y_m,
        expected_information=(
            _information_at(evidence, x_m, y_m) if information is None else information
        ),
        source_arc_index=source_arc_index,
    )


def _predicted_straddle(
    evidence: SpatialMetalPosterior,
    center_m: np.ndarray,
    normal: np.ndarray,
    threshold: float,
    field_of_view_m: float,
) -> bool:
    half_span_m = 0.5 * field_of_view_m
    first = center_m - half_span_m * normal
    second = center_m + half_span_m * normal
    first_probability = _sample_grid(evidence, evidence.posterior_mean, first[0], first[1])
    second_probability = _sample_grid(evidence, evidence.posterior_mean, second[0], second[1])
    if first_probability is None or second_probability is None:
        return False
    return (
        min(first_probability, second_probability)
        < threshold
        <= max(
            first_probability,
            second_probability,
        )
    )


def _direct_center_observed(
    evidence: SpatialMetalPosterior,
    center_m: np.ndarray,
) -> bool:
    coverage = _sample_grid(
        evidence,
        evidence.direct_coverage,
        float(center_m[0]),
        float(center_m[1]),
    )
    return coverage is not None and coverage > 0.0


def _direct_probe_footprint_covered(
    evidence: SpatialMetalPosterior,
    center_m: np.ndarray,
    field_of_view_m: float,
    minimum_direct_fraction: float,
) -> bool:
    """Whether every legal cell in one probe footprint meets graph direct support."""
    half_span_m = 0.5 * field_of_view_m
    tolerance_m = max(
        1e-15,
        64.0 * np.finfo(np.float64).eps * field_of_view_m,
    )
    rows, columns = evidence.domain_mask.shape
    column_centers_m = (
        evidence.origin_x_m + (np.arange(columns, dtype=np.float64) + 0.5) * evidence.cell_size_m
    )
    row_centers_m = (
        evidence.origin_y_m + (np.arange(rows, dtype=np.float64) + 0.5) * evidence.cell_size_m
    )
    selected_columns = np.flatnonzero(
        np.abs(column_centers_m - float(center_m[0])) <= half_span_m + tolerance_m
    )
    selected_rows = np.flatnonzero(
        np.abs(row_centers_m - float(center_m[1])) <= half_span_m + tolerance_m
    )
    if not len(selected_rows) or not len(selected_columns):
        return False
    row_start = int(selected_rows[0])
    row_stop = int(selected_rows[-1]) + 1
    column_start = int(selected_columns[0])
    column_stop = int(selected_columns[-1]) + 1
    legal = evidence.domain_mask[row_start:row_stop, column_start:column_stop]
    if not np.any(legal):
        return False
    coverage = evidence.direct_coverage[row_start:row_stop, column_start:column_stop]
    return bool(
        np.all(
            _sufficient_direct_support_mask(
                coverage[legal],
                minimum_direct_fraction,
            )
        )
    )


def _information_at(evidence: SpatialMetalPosterior, x_m: float, y_m: float) -> float:
    probability = _sample_grid(evidence, evidence.posterior_mean, x_m, y_m)
    confidence = _sample_grid(evidence, evidence.sampling_confidence, x_m, y_m)
    if probability is None:
        return 0.0
    if confidence is None:
        confidence = 0.0
    probability = float(np.clip(probability, 0.0, 1.0))
    confidence = float(np.clip(confidence, 0.0, 1.0))
    threshold_value = 1.0 - abs(2.0 * probability - 1.0)
    uncertainty = 1.0 - confidence
    return float(np.clip(threshold_value * uncertainty, 0.0, 1.0))


def _directly_covered(
    evidence: SpatialMetalPosterior,
    x_m: float,
    y_m: float,
    resolution_m: float,
) -> bool:
    center_column = math.floor((x_m - evidence.origin_x_m) / evidence.cell_size_m)
    center_row = math.floor((y_m - evidence.origin_y_m) / evidence.cell_size_m)
    radius_cells = math.ceil(0.5 * resolution_m / evidence.cell_size_m)
    rows, columns = evidence.domain_mask.shape
    row_start = max(0, center_row - radius_cells)
    row_stop = min(rows, center_row + radius_cells + 1)
    column_start = max(0, center_column - radius_cells)
    column_stop = min(columns, center_column + radius_cells + 1)
    if row_start >= row_stop or column_start >= column_stop:
        return False
    legal = evidence.domain_mask[row_start:row_stop, column_start:column_stop]
    if not np.any(legal):
        return False
    coverage = evidence.direct_coverage[row_start:row_stop, column_start:column_stop]
    return bool(np.all(np.isfinite(coverage[legal]) & (coverage[legal] > 0.0)))


def _sufficient_direct_support_mask(
    coverage: np.ndarray,
    minimum_direct_fraction: float,
) -> np.ndarray:
    tolerance = 64.0 * np.finfo(np.float64).eps
    values = np.asarray(coverage, dtype=np.float64)
    return np.isfinite(values) & (values > 0.0) & (values + tolerance >= minimum_direct_fraction)


def _sample_grid(
    evidence: SpatialMetalPosterior,
    values: np.ndarray | None,
    x_m: float,
    y_m: float,
) -> float | None:
    if values is None:
        return None
    column = math.floor((float(x_m) - evidence.origin_x_m) / evidence.cell_size_m)
    row = math.floor((float(y_m) - evidence.origin_y_m) / evidence.cell_size_m)
    rows, columns = evidence.domain_mask.shape
    if row < 0 or column < 0 or row >= rows or column >= columns:
        return None
    if not evidence.domain_mask[row, column]:
        return None
    value = float(values[row, column])
    return value if math.isfinite(value) else None


def _unknown_region_candidates(
    evidence: SpatialMetalPosterior,
    domain: SpatialInferenceDomain,
    config: BoundaryProbeConfig,
) -> tuple[tuple[ProbeIntent, ...], float]:
    unknown = np.asarray(evidence.domain_mask, dtype=bool) & ~(
        np.isfinite(evidence.direct_coverage) & (evidence.direct_coverage > 0.0)
    )
    if not np.any(unknown):
        return (), 0.0

    square_sizes = _largest_unknown_squares(unknown)
    largest_size = int(np.max(square_sizes))
    unresolved_bound = largest_size * evidence.cell_size_m / math.sqrt(2.0)
    candidates: list[ProbeIntent] = []
    qualifying = square_sizes > 0
    qualifying &= (
        square_sizes * evidence.cell_size_m / math.sqrt(2.0) >= config.discovery_resolution_m
    )
    local_maximum = np.ones(square_sizes.shape, dtype=bool)
    local_maximum[:-1] &= square_sizes[1:] < square_sizes[:-1]
    local_maximum[:, :-1] &= square_sizes[:, 1:] < square_sizes[:, :-1]
    local_maximum[:-1, :-1] &= square_sizes[1:, 1:] < square_sizes[:-1, :-1]
    for row, column in np.argwhere(qualifying & local_maximum):
        size = int(square_sizes[row, column])
        half_diagonal = size * evidence.cell_size_m / math.sqrt(2.0)
        point = np.array(
            (
                evidence.origin_x_m + (column + 1.0 - 0.5 * size) * evidence.cell_size_m,
                evidence.origin_y_m + (row + 1.0 - 0.5 * size) * evidence.cell_size_m,
            ),
            dtype=np.float64,
        )
        candidates.append(
            _intent_at(
                evidence,
                point,
                "unknown_region",
                None,
                information=_unknown_information(half_diagonal, domain.radius_m),
            )
        )
    return tuple(candidates), unresolved_bound


def _largest_unknown_squares(unknown: np.ndarray) -> np.ndarray:
    sizes = np.zeros(unknown.shape, dtype=np.int32)
    rows, columns = unknown.shape
    for diagonal in range(rows + columns - 1):
        row_start = max(0, diagonal - columns + 1)
        row_stop = min(rows, diagonal + 1)
        row_indices = np.arange(row_start, row_stop)
        column_indices = diagonal - row_indices
        active = unknown[row_indices, column_indices]
        sizes[row_indices[active], column_indices[active]] = 1
        interior = active & (row_indices > 0) & (column_indices > 0)
        interior_rows = row_indices[interior]
        interior_columns = column_indices[interior]
        sizes[interior_rows, interior_columns] += np.minimum(
            np.minimum(
                sizes[interior_rows - 1, interior_columns],
                sizes[interior_rows, interior_columns - 1],
            ),
            sizes[interior_rows - 1, interior_columns - 1],
        )
    return sizes


def _unknown_information(half_diagonal_m: float, radius_m: float) -> float:
    return float(np.clip(half_diagonal_m / radius_m, 0.0, 1.0))


def _inside_domain(
    x_m: float | None,
    y_m: float | None,
    domain: SpatialInferenceDomain,
) -> bool:
    if x_m is None or y_m is None or not math.isfinite(x_m) or not math.isfinite(y_m):
        return False
    tolerance_m = max(1e-15, 8.0 * np.finfo(np.float64).eps * domain.radius_m)
    return (
        math.hypot(x_m - domain.center_x_m, y_m - domain.center_y_m)
        <= domain.radius_m + tolerance_m
    )


def _deduplicate_candidates(
    candidates: tuple[ProbeIntent, ...],
    cell_size_m: float,
    internal_bridge_arc_indices: frozenset[int],
    seam_priorities: dict[tuple[object, ...], _SeamPriority],
) -> tuple[ProbeIntent, ...]:
    ordered = sorted(
        candidates,
        key=lambda probe: _deduplication_key(
            probe,
            internal_bridge_arc_indices,
            seam_priorities,
        ),
    )
    retained: list[ProbeIntent] = []
    threshold_m = 0.5 * cell_size_m
    for candidate in ordered:
        if any(
            math.hypot(
                candidate.target_x_m - existing.target_x_m,
                candidate.target_y_m - existing.target_y_m,
            )
            < (
                max(1e-15, 32.0 * np.finfo(np.float64).eps * cell_size_m)
                if candidate.reason == existing.reason == "corner"
                else threshold_m
            )
            for existing in retained
        ):
            continue
        retained.append(candidate)
    return tuple(retained)


def _semantic_priority(
    probe: ProbeIntent,
    internal_bridge_arc_indices: frozenset[int],
    seam_priorities: dict[tuple[object, ...], _SeamPriority],
) -> int:
    if probe.reason == "evidence_gap":
        return 0
    if _probe_identity(probe) in seam_priorities:
        return 1
    if (
        probe.reason == "frontier"
        and probe.source_arc_index is not None
        and probe.source_arc_index in internal_bridge_arc_indices
    ):
        return 2
    if probe.reason == "corner":
        return 3
    if probe.reason == "frontier":
        return 4
    if probe.reason == "hypothesis":
        return 5
    return 6


def _probe_identity(probe: ProbeIntent) -> tuple[object, ...]:
    return (
        probe.reason,
        probe.source_arc_index,
        probe.target_x_m,
        probe.target_y_m,
    )


def _deduplication_key(
    probe: ProbeIntent,
    internal_bridge_arc_indices: frozenset[int],
    seam_priorities: dict[tuple[object, ...], _SeamPriority],
) -> tuple[object, ...]:
    seam_priority = seam_priorities.get(_probe_identity(probe))
    return (
        _semantic_priority(probe, internal_bridge_arc_indices, seam_priorities),
        () if seam_priority is None else seam_priority.semantic,
        _REASON_PRIORITY[probe.reason],
        -probe.expected_information,
        () if seam_priority is None else seam_priority.stable_identity,
        -1 if probe.source_arc_index is None else probe.source_arc_index,
    )


def _ranking_key(
    probe: ProbeIntent,
    current_x_m: float,
    current_y_m: float,
    internal_bridge_arc_indices: frozenset[int],
    seam_priorities: dict[tuple[object, ...], _SeamPriority],
) -> tuple[object, ...]:
    position_x, position_y = _stage_xy(probe.position, "probe.position")
    travel_m = math.hypot(position_x - current_x_m, position_y - current_y_m)
    seam_priority = seam_priorities.get(_probe_identity(probe))
    return (
        _semantic_priority(probe, internal_bridge_arc_indices, seam_priorities),
        () if seam_priority is None else seam_priority.semantic,
        _REASON_PRIORITY[probe.reason],
        -probe.expected_information,
        travel_m,
        () if seam_priority is None else seam_priority.stable_identity,
        position_x,
        position_y,
        probe.target_x_m,
        probe.target_y_m,
        -1 if probe.source_arc_index is None else probe.source_arc_index,
    )


def _incomplete_reason(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    model: CarrierBoundaryModel,
    unresolved_bound_m: float,
    discovery_resolution_m: float,
) -> str | None:
    if evidence.posterior_mean is None:
        return "levels_unresolved"
    if any(vertex.kind == "frontier" for vertex in graph.vertices) or any(
        arc.status == "frontier" for arc in graph.arcs
    ):
        return "frontiers_remaining"
    if model.evidence_gaps:
        return "topology_evidence_gaps"
    if unresolved_bound_m >= discovery_resolution_m:
        return "unknown_regions_remaining"
    if not graph.complete:
        return graph.incomplete_reason or "boundary_graph_incomplete"
    return None


__all__ = [
    "BoundaryProbeConfig",
    "BoundaryProbeRanking",
    "ProbeIntent",
    "rank_boundary_probes",
]
